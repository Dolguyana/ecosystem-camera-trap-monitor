import os
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw
import sparrow_engine as spe

def run_ecosystem_monitoring(
    image_folder: str,
    output_folder: str,
    conf_threshold: float = 0.45,
) -> pd.DataFrame:
    """Детектирует животных, людей и транспорт через MegaDetector V6 (sparrow-engine),
    сохраняет фото с рамками и формирует таблицу статистики.
    """
    os.makedirs(output_folder, exist_ok=True)

    # Скачивает веса модели MegaDetector V6 один раз в локальный кэш
    spe.download_model("MDV6-yolov10-c")

    # Запускает пакетную детекцию по всем снимкам в папке
    results = spe.detect(
        image_folder,
        model="MDV6-yolov10-c",
        threshold=conf_threshold,
        recursive=True,
    )

    records = []
    for item in results:
        img_path = Path(item.path)
        labels = [d.label.lower() for d in item.detections]

        # Отрисовка рамок (bounding boxes) на копии снимка для визуальной проверки
        img = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        w, h = img.size

        for det in item.detections:
            # Координаты bbox в sparrow-engine: атрибуты x_min, y_min, x_max, y_max в диапазоне [0, 1]
            box = [
                det.bbox.x_min * w,
                det.bbox.y_min * h,
                det.bbox.x_max * w,
                det.bbox.y_max * h,
            ]
            draw.rectangle(box, outline="lime", width=3)
            text_y = max(0, box[1] - 14)
            draw.text(
                (box[0], text_y),
                f"{det.label} {det.confidence:.2f}",
                fill="lime",
            )

        img.save(Path(output_folder) / img_path.name)

        records.append({
            "filename": img_path.name,
            "is_empty": len(labels) == 0,
            "animals_count": labels.count("animal"),
            "humans_count": labels.count("person"),
            "vehicles_count": labels.count("vehicle"),
        })

    return pd.DataFrame(records)

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    report_df = run_ecosystem_monitoring(
        image_folder="data/sample_images",
        output_folder="results/annotated",
        conf_threshold=0.45,
    )
    report_df.to_csv("results/monitoring_report.csv", index=False)
    print(f"Готово! Обработано кадров: {len(report_df)}")
