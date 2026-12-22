# Verificación de reproducibilidad

El pipeline completo (`python src/run_all.py`) se ejecutó desde cero sobre el Excel original (≈ 5 min en total) y se comparó con los
resultados que sustentan el manuscrito:

- `stats.json`, `pooled.json`, `rob.json`, `eval_res.json`, `bench_res.json`: **idénticos** (tolerancia 1e-7).
- Las 9 figuras: **idénticas píxel a píxel** a las del manuscrito.
- `derive_res.json`: difiere en el tercer decimal del CV-RMSE de Pichones (nivel 3), porque el archivo original se generó antes de fijar
  la altitud de Pichones en 550 m. Los términos elegidos no cambian.
- Tabla 10 (sensibilidad a sensores), columnas de M3: el cálculo original usaba un M3 de tres términos y una altitud antigua de
  Pichones en el cálculo de Rn. Se corrigió: M3 de cuatro términos (el del artículo) y z = 550 m. Valores corregidos (Yarada; Pichones):
  Rs −10 % → −8.6; −8.9 · Rs −20 % → −16.4; −17.3 · u −50 % → −4.9; −2.2 · HR +7.5 → −6.2; −6.8 (%). M1 y M2 no cambian.
  El texto de Resultados del manuscrito se actualizó en consecuencia.
