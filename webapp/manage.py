#!/usr/bin/env python
"""Django manage.py - 프로젝트 루트 (수상관리/) 를 sys.path 에 추가하여
   기존 services/, pipeline.py 모듈을 그대로 import 할 수 있게 함.
"""
import os
import sys
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    project_root = here.parent
    sys.path.insert(0, str(project_root))  # 기존 pipeline.py / services / config 사용
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "webapp.settings")
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Django 가 설치되지 않았습니다. 'pip install -r requirements.txt' 먼저 실행하세요."
        ) from exc
    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
