# Laboratório 4 – Transformer Completo From Scratch

Este repositório contém a implementação do Laboratório 4 da disciplina Tópicos em Inteligência Artificial.

A proposta deste laboratório foi integrar todos os componentes desenvolvidos nos laboratórios anteriores para montar a arquitetura completa de um Transformer (Encoder-Decoder), simulando o funcionamento de um modelo de linguagem.

---

## O que foi desenvolvido

Durante este laboratório foram implementadas as seguintes partes:

### 1. Mecanismo de Atenção
Implementação do Scaled Dot-Product Attention, responsável por calcular a relevância entre tokens.

### 2. Feed Forward Network (FFN)
Rede densa aplicada posição a posição, com expansão de dimensionalidade e ativação ReLU.

### 3. Add & Norm
Aplicação de conexão residual seguida de normalização de camada.

### 4. Encoder
Bloco responsável por processar a entrada e gerar uma representação contextualizada.

Fluxo:
- Self-Attention
- Add & Norm
- FFN
- Add & Norm

### 5. Decoder
Bloco responsável por gerar a saída utilizando:
- Masked Self-Attention
- Cross Attention (com saída do encoder)
- FFN
- Add & Norm

### 6. Máscara Causal
Utilizada para impedir que o modelo veja tokens futuros durante a geração.

### 7. Loop Auto-Regressivo
Simulação da geração de texto token por token, iniciando com `<START>` e finalizando com `<EOS>`.

---

## Estrutura do projeto

```
transformer-completo
│
├── main.py
├── requirements.txt
│
└── src
    ├── attention.py
    ├── add_norm.py
    ├── ffn.py
    ├── encoder.py
    ├── decoder.py
    ├── transformer.py
    └── mask.py
```

---

## Como executar

Instale as dependências:

```
pip install -r requirements.txt
```

Execute o projeto:

```
python main.py
```

O programa irá gerar uma sequência simulando o processo de inferência do modelo.

---

## Observação

Partes geradas/complementadas com IA, revisadas por Guilherme Ruben.