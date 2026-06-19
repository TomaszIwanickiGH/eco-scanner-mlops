import torch
import torch.nn as nn
from torchvision import models
import onnxruntime as ort
import numpy as np
import time

print("1. Odtwarzanie struktury modelu i ładowanie wag...")
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 6) # Nasze 6 klas
model.load_state_dict(torch.load("garbage_resnet18.pth", map_location=torch.device('cpu')))
model.eval()

# Przygotowanie t losowego tensora o wymiarach jednego zdjęcia
dummy_input = torch.randn(1, 3, 224, 224)
onnx_path = "garbage_resnet18.onnx"

print("2. Eksportowanie modelu do formatu ONNX...")
# Usuwamy dynamic_axes, aby zmusić nową bibliotekę do prostego zapisu w jednym pliku
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output']
)
print(f"Sukces! Model został wyeksportowany i zapisany jako: {onnx_path}\n")

print("3. Przygotowanie testu wydajnościowego (100 losowych obrazów)...")
# Tworzymy listę 100 losowych obrazów testowych, aby zasymulować ruch produkcyjny
test_images = [torch.randn(1, 3, 224, 224) for _ in range(100)]

print("Uruchamianie inferencji w PyTorch CPU...")
pytorch_outputs = []
start_py = time.perf_counter()

with torch.no_grad():
    for img in test_images:
        out = model(img)
        pytorch_outputs.append(out.numpy())

end_py = time.perf_counter()
total_py_time = end_py - start_py

print("Uruchamianie inferencji w ONNX Runtime CPU...")
# Inicjalizujemy sesję ONNX Runtime wskazując wyłącznie procesor (CPU)
ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
input_name = ort_session.get_inputs()[0].name

ort_outputs = []
start_onnx = time.perf_counter()

for img in test_images:
    onnx_input = {input_name: img.numpy()}
    out = ort_session.run(None, onnx_input)
    ort_outputs.append(out[0])

end_onnx = time.perf_counter()
total_onnx_time = end_onnx - start_onnx

# Sprawdzenie zgodności za pomocą np.allclose
predictions_match = np.allclose(pytorch_outputs[0], ort_outputs[0], atol=1e-4)

print("\n================ PODSUMOWANIE DO RAPORTU ================")
print(f"Czy predykcje PyTorch i ONNX Runtime są zgodne?: {predictions_match}")
print("-" * 53)
print(f"Łączny czas dla 100 obrazów (PyTorch CPU):      {total_py_time:.4f} s")
print(f"Łączny czas dla 100 obrazów (ONNX Runtime CPU): {total_onnx_time:.4f} s")
print("-" * 53)
print(f"Średni czas na 1 obraz (PyTorch CPU):           {(total_py_time / 100) * 1000:.2f} ms")
print(f"Średni czas na 1 obraz (ONNX Runtime CPU):      {(total_onnx_time / 100) * 1000:.2f} ms")
print("=========================================================")