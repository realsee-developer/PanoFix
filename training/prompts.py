NORMAL_DEGRADED_PROMPT = (
    "Generate a high-quality panoramic image with the same viewpoint and layout as the first image. "
    "The first image is degraded and should be used only for geometry, viewpoint, and composition. "
    "Use the second image as a clean reference for texture, color, lighting, and visual details. "
    "Do not copy blur or degradation from the first image."
)

SCAFFOLD_ONLY_PROMPT = (
    "Restore the degraded panorama at the same viewpoint and preserve its layout. "
    "Infer realistic textures, lighting, and fine details from the visible scene. "
    "Remove rendering artifacts and blur."
)
