def get_manifests():
    from lmms_eval.models.registry_v2 import ModelManifest
    return [ModelManifest(
        model_id="llava_onevision_compact",
        simple_class_path="compact.llava_onevision.LlavaOneVisionCompact",
    ), ModelManifest(
        model_id="llava_video_compact",
        simple_class_path="compact.llava_video.LlavaVideoCompact",
    ), ModelManifest(
        model_id="internvl3_compact",
        simple_class_path="compact.internvl3.InternVL3Compact",
    )]
