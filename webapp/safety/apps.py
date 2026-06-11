from django.apps import AppConfig


class SafetyConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "safety"
    verbose_name = "공사현장 안전관리"

    def ready(self):
        # 파이프라인은 첫 요청 시 lazy 로드 (마이그레이션/admin만 쓰는 경우 GPU 점유 X)
        from .pipeline_runner import warmup_signal_handler  # noqa: F401
