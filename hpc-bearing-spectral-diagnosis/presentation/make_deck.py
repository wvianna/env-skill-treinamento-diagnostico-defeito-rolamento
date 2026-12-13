"""Gera a apresentacao da palestra (PPTX) a partir dos resultados reais.

Uso: .venv/bin/python -m presentation.make_deck
Saida: presentation/apresentacao_hpc_espectros.pptx
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "apresentacao_hpc_espectros.pptx"
METRICS = ROOT / "results" / "metrics"
PLOTS = ROOT / "results" / "plots"


def add_title(prs, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle
    return slide


def add_bullets(prs, title, items):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    body = slide.placeholders[1].text_frame
    body.text = items[0]
    for line in items[1:]:
        p = body.add_paragraph()
        p.text = line
        p.level = 1 if line.startswith("-") else 0
    return slide


def add_image(prs, title, image, caption=""):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title
    if Path(image).exists():
        slide.shapes.add_picture(str(image), Inches(0.6), Inches(1.5), width=Inches(8.8))
    if caption:
        box = slide.shapes.add_textbox(Inches(0.6), Inches(6.6), Inches(8.8), Inches(0.6))
        box.text_frame.text = caption
        box.text_frame.paragraphs[0].font.size = Pt(12)
    return slide


def add_table(prs, title, rows):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(0.8), Inches(1.6),
                                   Inches(8.4), Inches(0.4 * len(rows)))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            shape.table.cell(i, j).text = str(value)
    return slide


def main():
    ev = json.loads((METRICS / "evaluation.json").read_text(encoding="utf-8"))
    hist = json.loads((METRICS / "cnn_train_history.json").read_text(encoding="utf-8"))
    bench = METRICS / "benchmark_gpu.csv"
    m = ev["models"]

    prs = Presentation()
    add_title(
        prs,
        "Diagnóstico de rolamentos por assinaturas espectrais",
        "FFT + CNN 1D + HPC  ·  CWRU 12 kHz, canal Drive End  ·  4 classes",
    )
    add_bullets(prs, "O problema", [
        "Falha em rolamento de motor elétrico precisa ser detectada antes da parada.",
        "Sinal de vibração é ruidoso e não estacionário: a informação útil está na frequência.",
        "Objetivo: classificar normal / pista interna / pista externa / elemento rolante",
        "- Restrição do projeto: o modelo recebe SOMENTE o espectro de amplitude.",
        "- Nenhuma característica temporal (RMS, kurtosis, crest factor) como entrada.",
    ])
    add_bullets(prs, "Do sinal ao espectro", [
        "Segmentação: janela de 4096 amostras (0,341 s), sobreposição de 50%.",
        "Remoção do offset (média) e janela de Hann contra leakage espectral.",
        "FFT unilateral de amplitude: A = 2·|FFT(x·w)| / Σw",
        "Resolução Δf = fs/N = 12000/4096 = 2,93 Hz  →  2049 bins de 0 a 6000 Hz.",
        "- Cada arquivo gera dezenas de espectros independentes (janelas).",
    ])
    add_image(prs, "Assinaturas espectrais por classe",
              PLOTS / "espectros_medios_por_classe.png",
              "Média dos espectros de cada condição (janelas de 4096 amostras, Hann).")
    add_bullets(prs, "Conjunto de dados CWRU", [
        "Case Western Reserve University, 12 kHz, acelerômetro Drive End.",
        "40 arquivos: 4 cargas × (3 diâmetros de defeito) para cada falha + 4 de operação normal.",
        "2.913 janelas espectrais de 2.049 bins após a segmentação.",
        "Divisão POR ARQUIVO (grupo experimental): 26 treino / 7 validação / 7 teste.",
        "- Nenhuma janela do mesmo arquivo aparece em treino e teste.",
    ])
    add_bullets(prs, "Modelos comparados", [
        "Random Forest (300 árvores) sobre o vetor espectral.",
        "SVM RBF (C=10, γ=scale) sobre o mesmo vetor normalizado.",
        "CNN 1D treinada do zero: 3 blocos Conv1d(16/32/64, k=7)+BN+ReLU+MaxPool,",
        "  Global Average Pooling, Dropout 0,3, Linear(64→4). 18.628 parâmetros.",
        "- Normalização z-score por bin ajustada apenas no treino.",
    ])
    add_table(prs, "Resultados no conjunto de teste (467 janelas)", [
        ["Modelo", "Accuracy", "Macro F1"],
        ["Random Forest", f"{m['rf']['accuracy']:.4f}", f"{m['rf']['macro_f1']:.4f}"],
        ["SVM RBF", f"{m['svm']['accuracy']:.4f}", f"{m['svm']['macro_f1']:.4f}"],
        ["CNN 1D", f"{m['cnn']['accuracy']:.4f}", f"{m['cnn']['macro_f1']:.4f}"],
    ])
    add_image(prs, "Matriz de confusão — CNN 1D",
              METRICS / "cm_cnn.png",
              f"Melhor época {hist['best_epoch']} de {len(hist['history'])} "
              f"(macro-F1 de validação {hist['best_val_macro_f1']:.4f}).")
    add_bullets(prs, "Treinamento e HPC", [
        "Ambiente: Spack (python, numpy, scipy, scikit-learn, pandas, matplotlib) + wheel torch CUDA.",
        "Aplicação validada no nó GPU: 2 × NVIDIA A2 16 GB, driver 550.54, NCCL 2.21.5.",
        f"CNN: melhor época {hist['best_epoch']}, early stopping, {hist['n_params']:,} parâmetros.",
        "Jobs Slurm: test_gpu, train_cpu, train_1gpu, train_2gpu (DDP) e evaluate —",
        "- todos executados e concluídos com sucesso no cluster.",
        "- DDP: 1 processo/GPU, DistributedSampler, gradientes sincronizados,",
        "- checkpoint só no rank 0, early stopping idêntico nos dois ranks.",
    ])
    if bench.exists():
        import csv
        rows = list(csv.reader(bench.open(encoding="utf-8")))
        add_table(prs, "1 GPU vs 2 GPUs (medido)", [
            ["Config", "s/época", "amostras/s", "VRAM pico", "tempo total"],
            [rows[1][0], rows[1][5], rows[1][4], f"{rows[1][7]} MB", f"{rows[1][6]} s"],
            [rows[2][0], rows[2][5], rows[2][4], f"{rows[2][7]} MB", f"{rows[2][6]} s"],
        ])
    add_bullets(prs, "Aplicação de diagnóstico", [
        "Interface web (Gradio): envia .mat, .csv ou .npy de vibração.",
        "O app repete exatamente o pipeline do treino: segmentar → Hann → FFT → normalizar.",
        "Saída: classe, pontuações por condição, espectro com picos dominantes.",
        "- Softmax não é probabilidade calibrada — a ressalva aparece na tela.",
    ])
    add_bullets(prs, "Limitações e próximos passos", [
        "Subconjunto de 40 arquivos: não extrapolar para o CWRU completo.",
        "Todas as cargas de um bloco aparecem em treino e teste.",
        "Teste de generalização por carga/diâmetro não visto ainda não executado.",
        "Frequências características (BPFO/BPFI/BSF) não marcadas: geometria do",
        "- mancal não publicada na fonte consultada; não foram inventadas dimensões.",
    ])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"salvo {OUT} ({len(prs.slides._sldIdLst)} slides)")


if __name__ == "__main__":
    main()
