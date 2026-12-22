# FireDetection

Comparação de redes neurais convolucionais (CNNs) na detecção de fogo em imagens, com validação cruzada k-fold estratificada e comparação estatística pelo teste de Wilcoxon.

Este projeto foi baseado no repositório da KutralNet, de Angel Ayala et al.: [angel-ayala/kutralnet](https://github.com/angel-ayala/kutralnet), que contém a implementação original do artigo *KutralNet: A Portable Deep Learning Model for Fire Recognition*. A partir dele, foram adicionados outros modelos, o treinamento com k-fold e os notebooks de comparação e de medição de custo computacional.

## Notebooks

Código para treinamento da KutralNet Mobile Octave  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_KutralNet.ipynb)

Código para treinamento da MobileNetV3  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_MobileNetV3.ipynb)

Código para treinamento da ShuffleNetV2  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_ShuffleNetV2.ipynb)

Código para treinamento da EfficientNet-B0  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_EfficientNetB0.ipynb)

Código para treinamento da SqueezeNet 1.1  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_SqueezeNet.ipynb)

Código para treinamento da ResNet-18  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_ResNet18.ipynb)

Código para treinamento da ConvNeXt V2 Atto  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_ConvNeXtV2.ipynb)

Código para treinamento da MobileNetV4  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Treinamento_MobileNetV4.ipynb)

Código para comparação dos modelos  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Comparacao_Modelos.ipynb)

Código para medição do custo computacional (parâmetros, MACs e tempo de inferência)  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaique-Passos/FireDetection/blob/main/Medicao_Custo.ipynb)
