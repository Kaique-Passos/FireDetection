"""Análise das matrizes de confusão dos treinos K-fold (seção 4.3 da monografia).

Usa só o que o `run_kfold` já salva: as contagens VP/FP/VN/FN de cada fold
(kfold_results.csv) e as predições imagem a imagem de cada fold
(fold_XX/predictions_<val|test>.csv). Não precisa de GPU nem dos modelos."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from .models import models_conf

CLASSES = ['Não fogo', 'Fogo']  # índice 0 e 1, como no dataset
CLASS_NAMES = {'fire': 'Fogo', 'no_fire': 'Não fogo'}


def display_name(model):
    """Nome legível do modelo para tabelas e figuras (sem o '(ImageNet)')."""
    conf = models_conf.get(model)
    if conf is None:
        return model
    return conf['model_name'].replace(' (ImageNet)', '')
# end display_name

def fmt(value, decimals=1):
    """Número com vírgula decimal, como no texto da monografia."""
    return '{:.{}f}'.format(value, decimals).replace('.', ',')
# end fmt


# ---------------------------------------------------------------- contagens
RATES = {
    'Revocação': lambda tp, fp, tn, fn: tp / (tp + fn),
    'Especificidade': lambda tp, fp, tn, fn: tn / (tn + fp),
    'Taxa de falsos negativos': lambda tp, fp, tn, fn: fn / (tp + fn),
    'Taxa de falsos positivos': lambda tp, fp, tn, fn: fp / (fp + tn),
    'Acurácia balanceada': lambda tp, fp, tn, fn: (tp / (tp + fn) + tn / (tn + fp)) / 2,
}
COUNTS = {'VP': 'tp', 'FN': 'fn', 'FP': 'fp', 'VN': 'tn'}

def confusion_summary(resultados, split='test'):
    """Média e desvio padrão, nos folds, das contagens da matriz de confusão e
    das taxas derivadas dela. `resultados` é {modelo: kfold_results}.
    Retorna uma tabela numérica (colunas '<nome>' e '<nome> (dp)')."""
    rows = []
    for model, res in resultados.items():
        tp, fp, tn, fn = (res['{}_{}'.format(split, c)].astype(float)
                          for c in ('tp', 'fp', 'tn', 'fn'))
        row = {'Modelo': display_name(model)}
        for name, col in COUNTS.items():
            values = res['{}_{}'.format(split, col)].astype(float)
            row[name], row[name + ' (dp)'] = values.mean(), values.std()
        for name, rate in RATES.items():
            values = rate(tp, fp, tn, fn)
            row[name], row[name + ' (dp)'] = values.mean(), values.std()
        rows.append(row)
    return pd.DataFrame(rows)
# end confusion_summary

def format_summary(summary):
    """Versão para leitura de `confusion_summary`: 'média ± dp', contagens com
    uma casa decimal e taxas em porcentagem."""
    out = pd.DataFrame({'Modelo': summary['Modelo']})
    for name in COUNTS:
        out[name] = ['{} ± {}'.format(fmt(m), fmt(s))
                     for m, s in zip(summary[name], summary[name + ' (dp)'])]
    for name in RATES:
        out[name] = ['{}% ± {}'.format(fmt(100 * m), fmt(100 * s))
                     for m, s in zip(summary[name], summary[name + ' (dp)'])]
    return out
# end format_summary

def plot_confusion_matrices(resultados, split='test', file_path=None):
    """Uma matriz de confusão por modelo, com a média ± desvio padrão das
    contagens nos folds e a porcentagem de cada linha (classe real).
    A cor segue a porcentagem da linha, para comparar modelos na mesma escala."""
    models = list(resultados)
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.6), squeeze=False)

    for k, (ax, model) in enumerate(zip(axes[0], models)):
        res = resultados[model]
        col = lambda c: res['{}_{}'.format(split, c)].astype(float)
        # linhas: classe real (não fogo, fogo); colunas: classe prevista
        mean = np.array([[col('tn').mean(), col('fp').mean()],
                         [col('fn').mean(), col('tp').mean()]])
        std = np.array([[col('tn').std(), col('fp').std()],
                        [col('fn').std(), col('tp').std()]])
        row_pct = mean / mean.sum(axis=1, keepdims=True)

        ax.imshow(row_pct, cmap='Blues', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                color = 'white' if row_pct[i, j] > 0.5 else 'black'
                ax.text(j, i, '{} ± {}\n({}%)'.format(fmt(mean[i, j]), fmt(std[i, j]),
                                                     fmt(100 * row_pct[i, j])),
                        ha='center', va='center', color=color, fontsize=9)
        ax.set_xticks([0, 1], CLASSES)
        ax.set_yticks([0, 1], CLASSES if k == 0 else ['', ''])
        ax.set_xlabel('Classe prevista')
        if k == 0:
            ax.set_ylabel('Classe real')
        ax.set_title(display_name(model), fontsize=10)

    plt.tight_layout()
    if file_path is not None:
        plt.savefig(file_path, dpi=200, bbox_inches='tight')
    plt.show()
# end plot_confusion_matrices


# ------------------------------------------------------- predições por imagem
def load_predictions(run_path, split='test'):
    """Predições imagem a imagem de todos os folds de um treino, com a coluna
    'fold'. No teste, cada fold avalia as mesmas imagens."""
    folds = sorted(d for d in os.listdir(run_path) if d.startswith('fold_'))
    frames = []
    for fold_dir in folds:
        file_path = os.path.join(run_path, fold_dir, 'predictions_{}.csv'.format(split))
        if not os.path.exists(file_path):
            raise FileNotFoundError('{} não existe (treino antigo, de antes das predições '
                                    'por imagem?)'.format(file_path))
        df = pd.read_csv(file_path)
        df['fold'] = int(fold_dir.split('_')[1])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
# end load_predictions

def video_id(df):
    """Vídeo de origem de cada imagem do teste do FireNet: os nomes são
    '<video>_frame<n>.jpg' (por exemplo 'nofiresamp8_frame25.jpg')."""
    return df['image_id'].str.replace(r'_frame\d+.*$', '', regex=True)
# end video_id

def errors_by_video(predicoes):
    """Porcentagem de predições erradas por vídeo de origem (todos os frames
    do vídeo, nos 10 folds), para cada modelo. Mostra quais cenas concentram
    os falsos alarmes e os incêndios não detectados."""
    columns = []
    frames = None
    for model, df in predicoes.items():
        d = df.assign(video=video_id(df))
        g = d.groupby(['video', 'class'])
        columns.append((100 * (1 - g['correct'].mean())).rename(display_name(model)))
        if frames is None:
            frames = (g.size() / d['fold'].nunique()).rename('Frames')
    table = pd.concat([frames] + columns, axis=1)
    model_cols = [c.name for c in columns]
    table['Erro médio (%)'] = table[model_cols].mean(axis=1)
    table = table.reset_index().rename(columns={'video': 'Vídeo', 'class': 'Classe'})
    table['Classe'] = table['Classe'].map(CLASS_NAMES)
    table['Tipo de erro'] = np.where(table['Classe'] == 'Fogo', 'Falso negativo', 'Falso positivo')
    table['Frames'] = table['Frames'].astype(int)
    return table.sort_values('Erro médio (%)', ascending=False).reset_index(drop=True)
# end errors_by_video

def hard_images(predicoes):
    """Para cada imagem errada ao menos uma vez: porcentagem de folds em que
    cada modelo errou, erro médio entre os modelos, quantos modelos erram na
    maioria dos folds e a probabilidade média de fogo atribuída."""
    columns, probs = [], []
    for model, df in predicoes.items():
        g = df.groupby(['folder_path', 'image_id', 'class'])
        columns.append((100 * (1 - g['correct'].mean())).rename(display_name(model)))
        probs.append(g['prob_fire'].mean())
    table = pd.concat(columns, axis=1)
    model_cols = list(table.columns)
    table['Erro médio (%)'] = table[model_cols].mean(axis=1)
    table['Modelos que erram (maioria dos folds)'] = (table[model_cols] > 50).sum(axis=1)
    table['Prob. média de fogo'] = pd.concat(probs, axis=1).mean(axis=1)
    table = table[table['Erro médio (%)'] > 0].reset_index()
    table['Tipo de erro'] = np.where(table['class'] == 'fire', 'Falso negativo', 'Falso positivo')
    table['Vídeo'] = video_id(table)
    table['class'] = table['class'].map(CLASS_NAMES)
    table = table.rename(columns={'folder_path': 'Pasta', 'image_id': 'Imagem', 'class': 'Classe'})
    return table.sort_values(['Erro médio (%)', 'Imagem'], ascending=[False, True]).reset_index(drop=True)
# end hard_images

def show_hard_examples(hard, dataset_root, n=6, file_path=None):
    """Mostra as `n` imagens mais erradas de cada tipo (falsos positivos em
    cima, falsos negativos embaixo). Precisa das imagens do teste em
    `dataset_root` (pasta FireNetDataset com a subpasta Test)."""
    tipos = ['Falso positivo', 'Falso negativo']
    fig, axes = plt.subplots(len(tipos), n, figsize=(2.6 * n, 3.0 * len(tipos)), squeeze=False)
    for row, tipo in enumerate(tipos):
        selected = hard[hard['Tipo de erro'] == tipo].head(n)
        for col in range(n):
            ax = axes[row][col]
            ax.axis('off')
            if col >= len(selected):
                continue
            item = selected.iloc[col]
            img_path = os.path.join(dataset_root, item['Pasta'], item['Imagem'])
            if not os.path.exists(img_path):
                ax.text(0.5, 0.5, 'imagem não\nencontrada', ha='center', va='center')
                continue
            ax.imshow(Image.open(img_path).convert('RGB'))
            ax.set_title('{}\nerro médio {}%'.format(item['Vídeo'], fmt(item['Erro médio (%)'], 0)),
                         fontsize=8)
        axes[row][0].text(-0.08, 0.5, tipo, transform=axes[row][0].transAxes,
                          rotation=90, ha='right', va='center', fontsize=10)
    plt.tight_layout()
    if file_path is not None:
        plt.savefig(file_path, dpi=200, bbox_inches='tight')
    plt.show()
# end show_hard_examples
