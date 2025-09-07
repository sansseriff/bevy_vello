use bevy::{
    prelude::*,
    render::{
        camera::ExtractedCamera,
        mesh::Indices,
        render_asset::{RenderAssetUsages, RenderAssets},
        render_resource::{
            Extent3d, PrimitiveTopology, TextureDescriptor, TextureDimension, TextureFormat,
            TextureUsages,
        },
        renderer::{RenderDevice, RenderQueue},
        texture::GpuImage,
        view::{ExtractedView, NoFrustumCulling, RenderLayers},
    },
    sprite::MeshMaterial2d,
    window::{PrimaryWindow, Window, WindowResized},
};
use vello::kurbo::Affine;
use vello::{RenderParams, Scene};

use super::{
    VelloCanvasMaterial, VelloCanvasSettings, VelloEntityCountData, VelloFrameProfileData,
    VelloRenderSettings, VelloRenderer, extract::SSRenderTarget,
};
#[cfg(feature = "lottie")]
use crate::integrations::lottie::render::ExtractedLottieAsset;
#[cfg(feature = "svg")]
use crate::integrations::svg::render::ExtractedVelloSvg;
#[cfg(feature = "text")]
use crate::integrations::text::{VelloFont, render::ExtractedVelloText};
use crate::render::{VelloView, extract::ExtractedVelloScene};

pub fn setup_image(images: &mut Assets<Image>, width: u32, height: u32) -> Handle<Image> {
    let size = Extent3d {
        width,
        height,
        ..default()
    };

    // This is the texture that will be rendered to.
    let mut image = Image {
        texture_descriptor: TextureDescriptor {
            label: None,
            size,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            mip_level_count: 1,
            sample_count: 1,
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        },
        ..default()
    };

    // fill image.data with zeroes
    image.resize(size);
    images.add(image)
}

// Legacy sort_render_items removed. Its semantics (world vs screen split, z ascending within each, screen drawn last) are now performed inline per camera in render_frame.

/// Transforms all the vectors extracted from the game world and places them in
/// a scene, and renders the scene to a texture with WGPU
#[allow(clippy::complexity)]
pub fn render_frame(
    targets: Query<&SSRenderTarget>,
    views: Query<(&ExtractedCamera, &ExtractedView, Option<&RenderLayers>), With<Camera2d>>, 
    scenes: Query<&ExtractedVelloScene>,
    #[cfg(feature = "svg")] svgs: Query<&ExtractedVelloSvg>,
    #[cfg(feature = "lottie")] lotties: Query<&ExtractedLottieAsset>,
    #[cfg(feature = "text")] texts: Query<&ExtractedVelloText>,
    world_scale: Res<super::VelloWorldScale>,
    screen_scale: Res<super::VelloScreenScale>,
    #[cfg(feature = "text")] font_render_assets: Res<RenderAssets<VelloFont>>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    renderer: Res<VelloRenderer>,
    #[cfg(feature = "lottie")] mut velato_renderer: ResMut<super::VelatoRenderer>,
    render_settings: Res<VelloRenderSettings>,
    mut frame_profile: ResMut<VelloFrameProfileData>,
) {
    for ss_render_target in targets.iter() {
        let render_target_image = ss_render_target.image.clone();
        let gpu_image = match gpu_images.get(&render_target_image) { Some(i) => i, None => continue };
        let mut scene_buffer = Scene::new();

        for (camera, view, cam_layers_opt) in views.iter() {
            let viewport_size: UVec2 = camera.physical_viewport_size.unwrap();
            let cam_layers = cam_layers_opt.cloned().unwrap_or_default();
            // Only process if camera layers intersect target layers
            if !cam_layers.intersects(&ss_render_target.layers) { continue; }
            // Collect items + z for sorting
            enum LocalItem<'a> {
                Scene { scene: &'a ExtractedVelloScene, affine: Affine, z: f32 },
                #[cfg(feature = "svg")] Svg { svg: &'a ExtractedVelloSvg, affine: Affine, z: f32 },
                #[cfg(feature = "lottie")] Lottie { lottie: &'a ExtractedLottieAsset, affine: Affine, z: f32 },
                #[cfg(feature = "text")] Text { text: &'a ExtractedVelloText, affine: Affine, z: f32 },
            }
            let mut world_items: Vec<LocalItem> = Vec::new();
            let mut screen_items: Vec<LocalItem> = Vec::new();

            // Helper closure computing scene affine (inlined from removed code)
            let compute_scene_affine = |sc: &ExtractedVelloScene| {
                let world_transform = sc.transform;
                let is_scaled = sc.skip_scaling.is_none();
                let (pixels_x, pixels_y) = (viewport_size.x as f32, viewport_size.y as f32);
                let ndc_to_pixels_matrix = Mat4::from_cols_array_2d(&[
                    [pixels_x / 2.0, 0.0, 0.0, pixels_x / 2.0],
                    [0.0, pixels_y / 2.0, 0.0, pixels_y / 2.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]).transpose();
                if sc.ui_node.is_some() || sc.screen_space.is_some() {
                    let mut model_matrix = world_transform.compute_matrix();
                    if is_scaled { model_matrix *= Mat4::from_scale(Vec3::splat(screen_scale.0)); }
                    let cols = model_matrix.to_cols_array();
                    Affine::new([
                        cols[0] as f64, cols[1] as f64, cols[4] as f64, cols[5] as f64, cols[12] as f64, cols[13] as f64
                    ])
                } else {
                    let mut model_matrix = world_transform.compute_matrix();
                    if is_scaled { model_matrix *= Mat4::from_scale(Vec3::splat(world_scale.0)); }
                    model_matrix.w_axis.y *= -1.0;
                    let (projection_mat, view_mat) = {
                        let mut view_mat = view.world_from_view.compute_matrix();
                        view_mat.w_axis.y *= -1.0;
                        (view.clip_from_view, view_mat)
                    };
                    let view_proj_matrix = projection_mat * view_mat.inverse();
                    let raw_transform = ndc_to_pixels_matrix * view_proj_matrix * model_matrix;
                    let cols = raw_transform.to_cols_array();
                    Affine::new([
                        cols[0] as f64, -cols[1] as f64, -cols[4] as f64, cols[5] as f64, cols[12] as f64, cols[13] as f64
                    ])
                }
            };

            for scene in scenes.iter() {
                if !scene.layers.intersects(&ss_render_target.layers) { continue; }
                let affine = compute_scene_affine(scene);
                let screen = scene.ui_node.is_some() || scene.screen_space.is_some();
                let z = if screen { scene.z_index.map(|z| z.0 as f32).unwrap_or(scene.transform.translation().z) } else { scene.transform.translation().z };
                let item = LocalItem::Scene { scene, affine, z };
                if screen { screen_items.push(item); } else { world_items.push(item); }
            }

            #[cfg(feature = "svg")]
            for svg in svgs.iter() {
                if svg.alpha <= 0.0 { continue; }
                let affine = svg.compute_affine(view, svg.transform, viewport_size, world_scale.0, screen_scale.0);
                let screen = svg.ui_node.is_some() || svg.screen_space.is_some();
                let z = if screen { svg.z_index.map(|z| z.0 as f32).unwrap_or(svg.transform.translation().z) } else { svg.transform.translation().z };
                let item = LocalItem::Svg { svg, affine, z };
                if screen { screen_items.push(item); } else { world_items.push(item); }
            }

            #[cfg(feature = "lottie")]
            for lottie in lotties.iter() {
                if lottie.alpha <= 0.0 { continue; }
                let affine = lottie.compute_affine(view, lottie.transform, viewport_size, world_scale.0, screen_scale.0);
                let screen = lottie.ui_node.is_some() || lottie.screen_space.is_some();
                let z = if screen { lottie.z_index.map(|z| z.0 as f32).unwrap_or(lottie.transform.translation().z) } else { lottie.transform.translation().z };
                let item = LocalItem::Lottie { lottie, affine, z };
                if screen { screen_items.push(item); } else { world_items.push(item); }
            }

            #[cfg(feature = "text")]
            for text in texts.iter() {
                let affine = text.compute_affine(view, viewport_size, world_scale.0, screen_scale.0);
                let screen = text.ui_node.is_some() || text.screen_space.is_some();
                let z = if screen { text.z_index.map(|z| z.0 as f32).unwrap_or(text.transform.translation().z) } else { text.transform.translation().z };
                let item = LocalItem::Text { text, affine, z };
                if screen { screen_items.push(item); } else { world_items.push(item); }
            }

            // Helper to get z from LocalItem
            let z_of = |item: &LocalItem| -> f32 { match item { LocalItem::Scene{z,..} => *z, #[cfg(feature="svg")] LocalItem::Svg{z,..} => *z, #[cfg(feature="lottie")] LocalItem::Lottie{z,..} => *z, #[cfg(feature="text")] LocalItem::Text{z,..} => *z } };
            // Sort world (ascending z) and screen (ascending z) so screen items draw last (on top)
            world_items.sort_unstable_by(|a, b| z_of(a).partial_cmp(&z_of(b)).unwrap_or(std::cmp::Ordering::Equal));
            screen_items.sort_unstable_by(|a, b| z_of(a).partial_cmp(&z_of(b)).unwrap_or(std::cmp::Ordering::Equal));

            // Draw world then screen
            for item in world_items.into_iter().chain(screen_items.into_iter()) {
                match item {
                    LocalItem::Scene { scene, affine, .. } => {
                        scene_buffer.append(&scene.scene, Some(affine));
                    }
                    #[cfg(feature = "svg")]
                    LocalItem::Svg { svg, affine, .. } => {
                        if svg.alpha < 1.0 {
                            scene_buffer.push_layer(
                                vello::peniko::Mix::Normal,
                                svg.alpha,
                                affine,
                                &vello::kurbo::Rect::new(0.0, 0.0, svg.asset.width as f64, svg.asset.height as f64),
                            );
                        }
                        scene_buffer.append(&svg.asset.scene, Some(affine));
                        if svg.alpha < 1.0 { scene_buffer.pop_layer(); }
                    }
                    #[cfg(feature = "lottie")]
                    LocalItem::Lottie { lottie, affine, .. } => {
                        if lottie.alpha < 1.0 {
                            scene_buffer.push_layer(
                                vello::peniko::Mix::Normal,
                                lottie.alpha,
                                affine,
                                &vello::kurbo::Rect::new(0.0, 0.0, lottie.asset.width as f64, lottie.asset.height as f64),
                            );
                        }
                        let recolored = lottie.theme.as_ref().map(|cs| cs.recolor(&lottie.asset.composition));
                        let animation = recolored.as_ref().unwrap_or(&lottie.asset.composition);
                        velato_renderer.append(animation, lottie.playhead as f64, affine, 1.0, &mut scene_buffer);
                        if lottie.alpha < 1.0 { scene_buffer.pop_layer(); }
                    }
                    #[cfg(feature = "text")]
                    LocalItem::Text { text, affine, .. } => {
                        if let Some(font) = font_render_assets.get(text.text.style.font.id()) {
                            font.render(&mut scene_buffer, affine, &text.text, text.text_anchor);
                        }
                    }
                }
            }
        }

        frame_profile.n_paths = scene_buffer.encoding().n_paths;
        frame_profile.n_path_segs = scene_buffer.encoding().n_path_segments;
        frame_profile.n_clips = scene_buffer.encoding().n_clips;
        frame_profile.n_open_clips = scene_buffer.encoding().n_open_clips;

        renderer.lock().unwrap().render_to_texture(
            device.wgpu_device(),
            &queue,
            &scene_buffer,
            &gpu_image.texture_view,
            &RenderParams {
                base_color: vello::peniko::Color::TRANSPARENT,
                width: gpu_image.size.width,
                height: gpu_image.size.height,
                antialiasing_method: render_settings.antialiasing,
            },
        ).unwrap();
    }
}

// Returns the width and height of the available viewport space;
// camera viewport size if present, otherwise default to window size
pub fn get_viewport_size(
    camera_query: Query<&Camera, With<VelloView>>,
    window: Option<Single<&Window, With<PrimaryWindow>>>,
) -> (u32, u32) {
    if let Ok(camera) = camera_query.single() {
        if let Some(viewport) = &camera.viewport {
            return (viewport.physical_size.x, viewport.physical_size.y);
        }
    }

    // Prefer the PrimaryWindow, but if missing fall back to the first window to avoid panics
    let window = if let Some(w) = window.as_deref() {
        w
    } else {
        // Fallback: try any window
        // Safety: this runs in render schedule; okay to query world via system param in caller.
        // Here we cannot query directly, so return a sane default until PrimaryWindow appears.
        return (1, 1);
    };
    (
        window.resolution.physical_width(),
        window.resolution.physical_height(),
    )
}

pub fn resize_rendertargets(
    mut window_resize_events: EventReader<WindowResized>,
    mut query: Query<(&mut SSRenderTarget, &MeshMaterial2d<VelloCanvasMaterial>)>,
    mut images: ResMut<Assets<Image>>,
    mut target_materials: ResMut<Assets<VelloCanvasMaterial>>,
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    camera_query: Query<(&Camera, Option<&bevy::render::view::RenderLayers>), With<VelloView>>,
) {
    if window_resize_events.is_empty() {
        return;
    }

    // Map camera layers -> window entity (if targeted)
    use bevy::render::camera::RenderTarget as CamTarget;
    use bevy::window::WindowRef;
    let mut layer_to_window: Vec<(bevy::render::view::RenderLayers, Option<Entity>)> = Vec::new();
    for (cam, layers_opt) in camera_query.iter() {
        let layers = layers_opt.cloned().unwrap_or_default();
        let win = match cam.target.clone() {
            CamTarget::Window(WindowRef::Entity(e)) => Some(e),
            _ => None,
        };
        layer_to_window.push((layers, win));
    }

    // Collect resize events by window
    use std::collections::HashMap as StdHashMap;
    let mut resize_by_window: StdHashMap<Entity, (u32, u32)> = StdHashMap::new();
    for ev in window_resize_events.read() {
        resize_by_window.insert(ev.window, (ev.width as u32, ev.height as u32));
    }

    // info!("resizeing: {resize_by_window:?}");

    // Fallback size from primary
    let (fb_w, fb_h) = {
        // Provide a dummy Query<&Camera> for get_viewport_size with no filtering
        // We cannot easily reuse here; just use window resolution if present
        if let Some(w) = window.as_deref() {
            (w.resolution.physical_width(), w.resolution.physical_height())
        } else {
            (1, 1)
        }
    };

    for (mut target, target_mat_handle) in query.iter_mut() {
        // Find a matching window via layers
        let mut dims = None;
        for (layers, win_opt) in layer_to_window.iter() {
            if layers.intersects(&target.layers) {
                if let Some(win) = win_opt {
                    if let Some((w, h)) = resize_by_window.get(win) {
                        dims = Some((*w, *h));
                        break;
                    }
                }
            }
        }
        let (width, height) = dims.unwrap_or((fb_w, fb_h));
        if width == 0 || height == 0 { continue; }
        let image = setup_image(&mut images, width, height);
        if let Some(mat) = target_materials.get_mut(target_mat_handle.id()) {
            target.image = image.clone();
            mat.texture = image;
        }
        tracing::debug!(
            size = format!("Resized Vello render image to {:?}", (width, height))
        );

        info!("Resized Vello render image to {:?}", (width, height));
    }
}

#[allow(clippy::complexity)]
pub fn setup_ss_rendertargets(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut custom_materials: ResMut<Assets<VelloCanvasMaterial>>,
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    mut render_target_mesh_handle: Local<Option<Handle<Mesh>>>,
    settings: Res<VelloCanvasSettings>,
    camera_query: Query<&Camera, With<VelloView>>,
) {
    let (width, height) = get_viewport_size(camera_query, window);
    info!("this is the viewport size: {width}x{height}");

    let mesh_handle = render_target_mesh_handle.get_or_insert_with(|| {
        let mut rendertarget_quad = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );

        // Rectangle of the screen
        let verts = vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ];
        rendertarget_quad.insert_attribute(Mesh::ATTRIBUTE_POSITION, verts);

    let uv_pos = vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]; // corrected UVs
        rendertarget_quad.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv_pos);

        let indices = vec![0, 1, 2, 0, 2, 3];
        rendertarget_quad.insert_indices(Indices::U32(indices));

        meshes.add(rendertarget_quad)
    });
    // Spawn one fullscreen quad per configured layer set
    for layers in settings.render_layers.iter().cloned() {
        let texture_image = setup_image(&mut images, width, height);
        commands
            .spawn((
                SSRenderTarget { image: texture_image.clone(), layers: layers.clone() },
                Mesh2d(mesh_handle.clone()),
                MeshMaterial2d(custom_materials.add(VelloCanvasMaterial {
                    texture: texture_image,
                })),
            ))
            .insert(NoFrustumCulling)
            .insert(layers);
    }
}

/// Reinitialize for renderer settings changes.
pub fn render_settings_change_detection(
    mut commands: Commands,
    render_settings: Res<VelloRenderSettings>,
) {
    if render_settings.is_changed() && !render_settings.is_added() {
        // Replace renderer
        tracing::info!("Render settings changed, re-initializing vello...");
        commands.remove_resource::<VelloRenderer>();
        commands.init_resource::<VelloRenderer>();
    }
}

/// Hide the render target canvas if there is nothing to render
pub fn hide_when_empty(
    mut query_render_target: Query<&mut Visibility, With<SSRenderTarget>>,
    entity_count: Res<VelloEntityCountData>,
) {
    let is_empty = entity_count.n_scenes == 0;
    #[cfg(feature = "text")]
    let is_empty = is_empty && entity_count.n_texts == 0;
    #[cfg(feature = "svg")]
    let is_empty = is_empty && entity_count.n_svgs == 0;
    #[cfg(feature = "lottie")]
    let is_empty = is_empty && entity_count.n_lotties == 0;
    for mut visibility in query_render_target.iter_mut() {
        if is_empty {
            *visibility = Visibility::Hidden;
        } else {
            *visibility = Visibility::Inherited;
        }
    }
}
