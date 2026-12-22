# FireDetection

Comparação de redes neurais convolucionais (CNNs) na detecção de fogo em imagens, com validação cruzada k-fold estratificada e comparação estatística pelo teste de Wilcoxon.

Este projeto foi baseado no repositório da KutralNet [angel-ayala/kutralnet](https://github.com/angel-ayala/kutralnet).

## Como usar

Os notebooks rodam no Google Colab, sem instalar nada no computador. É preciso ter uma conta Google: os resultados são salvos no seu Google Drive, em `MyDrive/historico_treinamentos`, e os passos 2 e 3 os leem de lá.

**1. Treinar os modelos → 2. Comparar os resultados → 3. Medir o custo computacional**

### Passo 1: Treinar os modelos

Em cada notebook, selecione a GPU (*Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4*), clique em *Executar tudo* e autorize o acesso ao Drive. Os passos 2 e 3 precisam dos cinco treinos concluídos. Se o Colab desconectar, execute de novo: os folds já concluídos são pulados.

| Modelo | Notebook |
|---|---|
| KutralNet Mobile Octave | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_KutralNet.ipynb) |
| SqueezeNet 1.1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_SqueezeNet.ipynb) |
| ShuffleNetV2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_ShuffleNetV2.ipynb) |
| MobileNetV4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_MobileNetV4.ipynb) |
| ConvNeXt V2 Atto | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_ConvNeXtV2.ipynb) |

### Passo 2: Comparar os modelos

Métricas, testes estatísticos, ranking e matrizes de confusão. Não precisa de GPU.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Comparacao_Modelos.ipynb)

### Passo 3: Medir o custo computacional

Parâmetros, MACs e tempo de inferência na GPU e na CPU. Selecione a GPU T4, como no passo 1.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Medicao_Custo.ipynb)
