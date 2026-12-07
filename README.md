# SMARTVISION QC

**Sistema Inteligente de Inspeção de Qualidade Industrial com ESP32-CAM, Inteligência Artificial (YOLO) e Detecção Visual de Defeitos**

> Para a instalação passo a passo, conexão da câmera, inspeção automática e treinamento, consulte o [Guia de uso](GUIA_DE_USO.md).

---

## 1. Objetivo do Projeto

O **SMARTVISION QC** é uma estação completa de inspeção visual automatizada para controle de qualidade industrial. Utilizando uma câmera **ESP32-CAM AI Thinker (sensor OV2640)** conectada via USB/Serial a um computador com **OpenCV**, **PyTorch** e **Ultralytics YOLO**, o sistema não apenas classifica peças como **APROVADA**, **REPROVADA** ou **INDETERMINADA**, mas também detecta, localiza com precisão por coordenadas e destaca visualmente cada defeito encontrado (`risco`, `trinca`, `amassado`, `deformacao`, `mancha`, `falha_acabamento` e classes personalizadas).

Principais recursos:
- Captura manual e automática via ESP32-CAM com protocolo serial binário validado por cabeçalho mágico e CRC32.
- Validação técnica de imagem (resolução, brilho, contraste e nitidez) antes da inferência.
- Detecção e localização de defeitos com YOLO, bounding boxes coloridas, etiquetas e confiança individual.
- Motor de decisão configurável (limiar de confiança, classes críticas, máximo de defeitos tolerados).
- Módulo completo de dataset, anotação YOLO, Data Augmentation, treinamento, avaliação (`Precision`, `Recall`, `F1-score`, `mAP50`, `mAP50-95`, Matriz de Confusão) e versionamento de modelos.
- Banco de dados SQLite persistente, histórico pesquisável, gráficos Plotly em tempo real, exportação CSV e relatório individual em PDF.

---

## 2. Estrutura do Projeto

```text
trabalho_novo/
├── firmware/
│   └── esp32_cam/
│       ├── esp32_cam.ino         # Firmware ESP32-CAM (OV2640 + protocolo serial binário)
│       └── platformio.ini        # Configuração PlatformIO opcional
├── backend/
│   ├── camera/
│   │   └── serial_receiver.py    # Recepção USB/Serial, CRC32, reconexão e fila de frames
│   ├── processing/
│   │   └── image_processing.py   # Decodificação OpenCV, validação técnica e desenho de marcações
│   ├── ai/
│   │   ├── dataset_manager.py    # Organização train/val/test, validação e Data Augmentation
│   │   ├── train.py              # Treinamento/fine-tuning YOLO com métricas por época
│   │   ├── evaluate.py           # Avaliação val/test e matriz de confusão
│   │   ├── model_manager.py      # Registro, comparação e seleção do modelo ativo
│   │   └── detector.py           # Motor de inferência e classificação final das peças
│   ├── database/
│   │   └── database.py           # Persistência SQLite (inspeções, detecções, KPIs)
│   └── reports/
│       └── report_generator.py   # Geração de PDF individual e exportação CSV
├── dashboard/
│   ├── app.py                    # Entrada principal Streamlit
│   ├── pages/
│   │   ├── 1_Estacao_Inspecao.py
│   │   ├── 2_Historico_Inspecoes.py
│   │   ├── 3_Estatisticas_Analises.py
│   │   ├── 4_Treinamento_IA.py
│   │   └── 5_Configuracoes_QC.py
│   ├── components/
│   │   ├── state_manager.py
│   │   └── ui_components.py
│   └── styles/
│       └── industrial.css
├── dataset/
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
├── models/
├── captures/{original,analyzed}/
├── reports/
├── tests/
│   └── test_smartvision_qc.py
├── config.py
├── requirements.txt
└── README.md
```

---

## 3. Hardware Necessário

- **ESP32-CAM AI Thinker** com sensor **OV2640**.
- **Conversor USB-TTL** (FTDI, CP2102 ou CH340) ou placa gravadora ESP32-CAM-MB.
- Fonte de alimentação estável **5V / >= 1A** (quedas de tensão causam falhas de câmera ou resets durante transmissão).
- Suporte fixo com iluminação uniforme para posicionamento das peças industriais.
- Computador Windows/Linux com porta USB e Python 3.10+ (validado em Python 3.14).

### Ligações ESP32-CAM <-> Conversor USB-TTL

| ESP32-CAM | Conversor USB-TTL | Observação |
|---|---|---|
| `5V` | `5V` | Alimentação principal |
| `GND` | `GND` | Terra comum |
| `U0R` (GPIO 3) | `TX` | Recepção serial |
| `U0T` (GPIO 1) | `RX` | Transmissão serial |
| `IO0` | `GND` | **Somente durante gravação do firmware** (remova após gravar) |

---

## 4. Instalação do Python e Dependências

1. Instale o **Python 3.10 ou superior** (em Windows, marque *"Add Python to PATH"*).
2. No diretório do projeto, instale as dependências documentadas:

```bash
pip install -r requirements.txt
```

Principais bibliotecas utilizadas:
- `ultralytics`, `torch`, `torchvision`, `PyYAML`
- `opencv-python`, `numpy`, `pillow`
- `pyserial`
- `streamlit`, `plotly`, `pandas`
- `reportlab`, `pytest`

---

## 5. Configuração da ESP32-CAM (Firmware)

### Opção A — Arduino IDE
1. Instale o pacote de placas **ESP32 by Espressif Systems** no Gerenciador de Placas.
2. Abra `firmware/esp32_cam/esp32_cam.ino`.
3. Selecione a placa **AI Thinker ESP32-CAM**.
4. Conecte `GPIO 0` ao `GND`, pressione `RST`, faça o upload e, ao finalizar, remova o jumper `GPIO 0 -> GND` e pressione `RST` novamente.

### Opção B — PlatformIO
1. Abra a pasta `firmware/esp32_cam` no VS Code com PlatformIO.
2. Execute `pio run -t upload`.

### Protocolo Serial Confiável
- Baudrate padrão: `921600` bps (configurável no dashboard).
- Pacote binário com cabeçalho `0xAA 0x55 'S' 'V'`, tipo do pacote (`IMAGE`, `STATUS`, `ACK`), sequência (`uint32`), tamanho do payload (`uint32`), payload JPEG/JSON, **CRC32 IEEE 802.3** e marcador de fim `0x55 0xAA 0x0D 0x0A`.

---

## 6. Configuração da Porta COM

1. Conecte a ESP32-CAM ao computador via USB.
2. No Windows, confirme o número da porta no **Gerenciador de Dispositivos → Portas (COM e LPT)** (ex.: `COM3`, `COM4`).
3. Na tela **Estação de Inspeção** do dashboard, selecione a porta COM detectada, escolha o baudrate (`921600` por padrão) e clique em **Conectar**.

---

## 7. Como Adicionar Imagens e Fazer Anotações

Para treinar o detector YOLO com precisão industrial, utilize imagens reais das suas peças com e sem defeitos, devidamente anotadas:

1. **Pelo Dashboard (`Treinamento & IA → Dataset e Anotações`)**:
   - Envie imagens para `train`, `val` ou `test`.
   - Utilize o editor visual integrado de bounding boxes ou importe arquivos `.txt` no padrão YOLO.
2. **Com ferramentas dedicadas (LabelImg ou CVAT — recomendado para grandes lotes)**:
   - Exporte as anotações no formato **YOLO** (`class_id x_center y_center width height` normalizados entre `0` e `1`).
   - Salve as imagens em `dataset/images/{train,val,test}/` e os respectivos `.txt` em `dataset/labels/{train,val,test}/`.

Classes iniciais configuradas (editáveis em **Configurações & Logs → Classes de Defeitos**):
- `0`: `risco`
- `1`: `trinca`
- `2`: `amassado`
- `3`: `deformacao`
- `4`: `mancha`
- `5`: `falha_acabamento`

> **Atenção:** Imagens apenas de peças boas (sem anotações de defeito) não ensinam o modelo a localizar defeitos. Inclua exemplos anotados de todas as classes desejadas.

---

## 8. Como Treinar a IA

1. Acesse **Treinamento & IA → Dataset e Anotações** e verifique o painel de auditoria (certifique-se de não haver erros de formato e de haver exemplos em `train` e `val`).
2. Opcionalmente, execute **Gerar Data Augmentation (train)** para criar variações de brilho, contraste e espelhamento preservando as caixas.
3. Na aba **Treinamento e Métricas**:
   - Escolha a arquitetura base (`yolo11n.pt` ou `yolov8n.pt`).
   - Defina épocas, tamanho de entrada (`640`), batch size e nome da versão.
   - Clique em **Iniciar Treinamento Real** e acompanhe as métricas (`Precision`, `Recall`, `F1-score`, `mAP50`, `mAP50-95`).
4. Ao finalizar, o melhor peso (`best.pt`) é salvo em `models/<versao>/best.pt` e pode ser avaliado com Matriz de Confusão e comparado na aba **Versões de Modelos**.

---

## 9. Como Iniciar o Dashboard

Na raiz do projeto (`trabalho_novo`), você pode iniciar tudo com um único comando ou duplo clique:

- **Pelo Windows (duplo clique):** execute `iniciar_smartvision.bat`
- **Pelo terminal (Python):**

```bash
python start.py
```

*(Alternativamente, diretamente via Streamlit: `python -m streamlit run dashboard/app.py`)*

O script `start.py` verifica as dependências, inicializa os diretórios, `dataset.yaml` e o banco SQLite, exibe o diagnóstico rápido das portas COM/modelo e abre o dashboard no navegador em `http://localhost:8501`.

Para executar os testes automatizados do sistema:

```bash
python -m pytest -v
```

---

## 10. Como Realizar Inspeções

- **Com ESP32-CAM conectada**:
  - Ajuste resolução (ex.: `VGA` ou `SVGA`), intervalo de captura e Flash LED.
  - Clique em **Capturar** para inspeção manual unitária ou **Iniciar** para inspeção automática contínua.
- **Sem câmera (teste manual ou modo demonstração)**:
  - Use a área **Inspeção Rápida por Arquivo** (Estação de Inspeção) ou **Área de Teste Manual** (`Treinamento & IA`) para enviar fotos de peças.
  - Caso ainda não exista um modelo treinado, o sistema bloqueia classificações falsas e permite ativar explicitamente o **Modo Demonstração** para testar o fluxo de validação OpenCV, SQLite e PDF sem inventar defeitos.

---

## 11. Como Interpretar os Resultados

- **APROVADA**: Imagem válida tecnicamente e sem defeitos relevantes acima dos limites configurados.
- **REPROVADA**: Um ou mais defeitos detectados acima da confiança mínima (ou presença de defeito crítico configurado). As regiões afetadas aparecem destacadas com bounding box, etiqueta e percentual de confiança.
- **INDETERMINADA**: Imagem com falha técnica (escura, superexposta, desfocada ou corrompida), detecção em zona de baixa confiança ou ausência de modelo treinado carregado. **Imagens inválidas nunca são aprovadas automaticamente.**

> **Nota técnica:** A confiança de detecção da IA indica probabilidade estatística do modelo e não substitui validação metrológica periódica com peças-padrão conhecidas.

---

## 12. Solução de Problemas

- **Porta COM não aparece**: Verifique driver do conversor USB-TTL (CH340/CP2102), cabo USB de dados e se o Serial Monitor da Arduino IDE não está ocupando a porta.
- **Erro de câmera na ESP32-CAM (`CAMERA_INIT_FAILED`)**: Verifique encaixe do cabo flat do sensor OV2640 e garanta fonte de alimentação 5V estável.
- **Erros de CRC32 na serial**: Reduza o baudrate de `921600` para `460800` ou `115200` e utilize cabos curtos.
- **Muitas peças indo para `INDETERMINADA`**: Verifique iluminação da bancada, foco da lente OV2640 e revise os limites de nitidez/brilho em **Configurações & Logs**.
- **Aviso de ausência de modelo treinado**: Treine um modelo na página **Treinamento & IA** com imagens anotadas reais ou ative o **Modo Demonstração** apenas para testes de infraestrutura.
