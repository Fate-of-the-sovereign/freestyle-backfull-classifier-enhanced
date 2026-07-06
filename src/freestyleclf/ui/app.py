from __future__ import annotations

from pathlib import Path

from freestyleclf.ml.inference import demo_predict_image, hf_predict_image


def run_ui(backend: str = "demo", model_path: str | None = None) -> None:
    try:
        import streamlit as st  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError('Install web dependencies: pip install -e ".[web]"') from exc

    st.set_page_config(page_title="Freestyle bFFF Classifier", layout="centered")
    st.title("Классификация фаз Back Full-Full-Full")
    st.caption("Учебный интерфейс для практической части итоговой работы")
    file = st.file_uploader("Загрузите кадр", type=["jpg", "jpeg", "png"])
    if file is not None:
        tmp_path = Path("artifacts/ui_uploaded_image.jpg")
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_bytes(file.read())
        st.image(str(tmp_path), caption="Загруженный кадр")
        if backend == "demo":
            result = demo_predict_image(tmp_path)
            st.json(result)
        else:
            if not model_path:
                st.error("Укажите путь к модели")
            else:
                st.json(hf_predict_image(model_path, tmp_path))
