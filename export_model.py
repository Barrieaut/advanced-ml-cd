import os
import torch
from transformers import RobertaForSequenceClassification


def export_roberta_onnx(output_path="model/model.onnx"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if os.path.exists(output_path):
        print(f"Model already exists at {output_path}")
        return

    print("Downloading and exporting roberta-base to ONNX...")
    model = RobertaForSequenceClassification.from_pretrained("roberta-base")
    model.eval()

    dummy_input_ids = torch.ones((1, 8), dtype=torch.long)
    dummy_attention_mask = torch.ones((1, 8), dtype=torch.long)

    torch.onnx.export(
        model,
        (dummy_input_ids, dummy_attention_mask),
        output_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"}
        },
        opset_version=14
    )
    print(f"Successfully exported ONNX model to {output_path}")


if __name__ == "__main__":
    export_roberta_onnx()
