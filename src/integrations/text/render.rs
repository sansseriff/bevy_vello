use bevy::{
    prelude::*,
    render::{
        Extract,
        camera::ExtractedCamera,
        sync_world::TemporaryRenderEntity,
        view::{ExtractedView, RenderLayers},
    },
};
use vello::kurbo::Affine;

use super::{VelloFont, VelloTextAnchor, VelloTextSection};
use crate::{
    VelloScreenSpace,
    render::{
        SkipEncoding, SkipScaling, VelloEntityCountData, VelloScreenScale, VelloView,
        VelloWorldScale,
    },
};
#[derive(Component, Clone)]
pub struct ExtractedVelloText {
    pub text: VelloTextSection,
    pub text_anchor: VelloTextAnchor,
    pub transform: GlobalTransform,
    pub ui_node: Option<ComputedNode>,
    pub screen_space: Option<VelloScreenSpace>,
    pub skip_scaling: Option<SkipScaling>,
    pub z_index: Option<ZIndex>,
}

pub fn extract_text(
    mut commands: Commands,
    query_views: Query<
        (&ExtractedCamera, Option<&RenderLayers>),
        (With<Camera2d>, With<VelloView>),
    >,
    query_scenes: Extract<
        Query<
            (
                &VelloTextSection,
                &VelloTextAnchor,
                &GlobalTransform,
                &ViewVisibility,
                &InheritedVisibility,
                Option<&RenderLayers>,
                Option<&ComputedNode>,
                Option<&VelloScreenSpace>,
                Option<&SkipScaling>,
                Option<&ZIndex>,
            ),
            Without<SkipEncoding>,
        >,
    >,
    fonts: Extract<Res<Assets<VelloFont>>>,
    mut frame_data: ResMut<VelloEntityCountData>,
) {
    let mut n_texts = 0;
    let mut views: Vec<_> = query_views.iter().collect();
    views.sort_unstable_by_key(|(camera, _)| camera.order);
    for (
        text,
        text_anchor,
        transform,
        view_visibility,
        inherited_visibility,
        render_layers,
        ui_node,
        screen_space,
        skip_scaling,
        z_index,
    ) in query_scenes.iter()
    {
        if !view_visibility.get() || !inherited_visibility.get() { continue; }
        if fonts.get(text.style.font.id()).is_none() { continue; }
        let asset_render_layers = render_layers.unwrap_or_default();
        if views.iter().any(|(_, cam_layers)| asset_render_layers.intersects(cam_layers.unwrap_or_default())) {
            commands.spawn((ExtractedVelloText {
                text: text.clone(),
                text_anchor: *text_anchor,
                transform: *transform,
                ui_node: ui_node.cloned(),
                screen_space: screen_space.cloned(),
                skip_scaling: skip_scaling.cloned(),
                z_index: z_index.cloned(),
            }, TemporaryRenderEntity));
            n_texts += 1;
        }
    }
    frame_data.n_texts = n_texts;
}
impl ExtractedVelloText {
    pub fn compute_affine(
        &self,
        view: &ExtractedView,
        viewport_size: UVec2,
        world_scale: f32,
        screen_scale: f32,
    ) -> Affine {
        let screen_scale_matrix = Mat4::from_scale(Vec3::new(screen_scale, screen_scale, 1.0));
        let world_scale_matrix = Mat4::from_scale(Vec3::new(world_scale, world_scale, 1.0));
        let world_transform = self.transform;
        let is_scaled = self.skip_scaling.is_none();
        let (pixels_x, pixels_y) = (viewport_size.x as f32, viewport_size.y as f32);
        let ndc_to_pixels_matrix = Mat4::from_cols_array_2d(&[
            [pixels_x / 2.0, 0.0, 0.0, pixels_x / 2.0],
            [0.0, pixels_y / 2.0, 0.0, pixels_y / 2.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        .transpose();

        let transform: [f64; 6] = if self.ui_node.is_some() || self.screen_space.is_some() {
            let mut model_matrix = world_transform.compute_matrix();
            if is_scaled { model_matrix *= screen_scale_matrix; }
            let raw_transform = model_matrix;
            let cols = raw_transform.to_cols_array();
            [cols[0] as f64, cols[1] as f64, cols[4] as f64, cols[5] as f64, cols[12] as f64, cols[13] as f64]
        } else {
            let mut model_matrix = world_transform.compute_matrix();
            if is_scaled { model_matrix *= world_scale_matrix; }
            model_matrix.w_axis.y *= -1.0; // flip for vello y-down
            let (projection_mat, view_mat) = {
                let mut view_mat = view.world_from_view.compute_matrix();
                view_mat.w_axis.y *= -1.0; // flip view y
                (view.clip_from_view, view_mat)
            };
            let view_proj_matrix = projection_mat * view_mat.inverse();
            let raw_transform = ndc_to_pixels_matrix * view_proj_matrix * model_matrix;
            let cols = raw_transform.to_cols_array();
            [cols[0] as f64, -cols[1] as f64, -cols[4] as f64, cols[5] as f64, cols[12] as f64, cols[13] as f64]
        };
        Affine::new(transform)
    }
}
