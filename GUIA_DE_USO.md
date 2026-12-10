# Guia de uso do SMARTVISION QC

Este guia mostra o que é necessário para iniciar o dashboard, conectar a ESP32-CAM, inspecionar peças e preparar um modelo YOLO.

## 1. O que você precisa

### Computador

- Windows, Linux ou macOS com Python 3.10 ou superior.
- Cabo USB de dados e uma porta USB disponível.
- Internet durante a instalação das bibliotecas e, possivelmente, no primeiro treinamento para baixar os pesos iniciais do YOLO.
- Uma GPU NVIDIA ajuda a treinar mais rápido, mas não é obrigatória. Sem ela, o treinamento pode demorar bastante.

### Câmera e alimentação

- ESP32-CAM AI Thinker com câmera OV2640.
- Placa ESP32-CAM-MB ou conversor USB-TTL compatível (FTDI/FT232, CP2102 ou CH340), com driver instalado.
- Fonte estável de 5 V. A ESP32-CAM pode reiniciar ou falhar ao capturar se a alimentação for fraca.
- Suporte para manter a peça e a câmera imóveis, com iluminação consistente.

Se a sua ESP32-CAM já está em uma placa USB e aparece como uma porta COM, não precisa refazer as ligações UART. Se estiver usando um conversor USB-TTL separado, ligue GND com GND, TX do conversor em U0R/RX da ESP32-CAM e RX do conversor em U0T/TX. Use lógica serial de 3,3 V e alimente a placa conforme as especificações dela.

## 2. Iniciar o programa

1. Abra a pasta do projeto `trabalho_novo`.
2. No Windows, dê duplo clique em `iniciar_smartvision.bat`. O inicializador verifica as dependências e instala as que estiverem faltando.
3. Aguarde o navegador abrir em `http://localhost:8501`.

Também é possível iniciar pelo terminal aberto na pasta do projeto:

```bash
python start.py --install-deps
```

Para encerrar, volte à janela do terminal e pressione `Ctrl+C`.

## 3. Gravar o firmware na ESP32-CAM

Faça isso uma vez ou sempre que uma atualização do arquivo `.ino` pedir nova gravação.

1. Abra o Arduino IDE e abra `firmware/esp32_cam/esp32_cam.ino` dentro da pasta do projeto.
2. No Arduino IDE, selecione **AI Thinker ESP32-CAM** em **Ferramentas → Placa** e a porta da câmera em **Ferramentas → Porta** (por exemplo, COM5).
3. Feche o dashboard ou clique em **Desconectar** na estação. Feche também o Monitor Serial; somente um programa pode usar a porta COM por vez.
4. Para placas que exigem modo de gravação, conecte IO0/GPIO0 ao GND, pressione RST e clique em **Carregar**. Use velocidade de upload de 115200 se uma velocidade maior falhar.
5. Quando o Arduino IDE informar que a gravação terminou, remova a ligação IO0–GND e pressione RST novamente.

**Atenção às velocidades:** 115200 pode ser usada para gravar o firmware. Durante o funcionamento, este firmware conversa com o dashboard a **921600 bps**.

## 4. Conectar e ver o vídeo

1. Abra o dashboard e vá para **Estação de inspeção**.
2. Selecione a porta COM que corresponde ao adaptador da câmera e escolha **921600** em **Velocidade (bps)**.
3. Clique em **Conectar**. A estação usa inspeção automática com vídeo ao vivo.
4. Em **Ajustes**, use estas configurações para priorizar fluidez:
   - Resolução: **QQVGA (160 × 120) — mais fluido** para preview; use QVGA quando precisar de mais detalhe para a análise.
   - Pausa entre quadros: **0 ms** (a taxa real depende do tamanho do JPEG, compressão e limite da UART).
   - Compressão JPEG: **63** (mais compressão gera arquivos menores e reduz detalhes).
5. Clique em **Aplicar na câmera** e depois em **Iniciar**. O botão **Capturar** solicita uma imagem única.

O botão **Testar PING** verifica se a placa responde; ele não inicia o vídeo. A fluidez também depende do tamanho dos JPEGs, do adaptador USB-serial, do cabo e da velocidade de transmissão.

O vídeo ao vivo e a inspeção automática funcionam juntos. Antes de gravar firmware, pare/desconecte a câmera no dashboard para liberar a porta.

### Fluidez do preview pela USB

O computador desta instalação usa Ethernet, então o vídeo e a inspeção usam a USB serial. O firmware mantém a captura RGB565 e comprime em JPEG por software. Para priorizar fluidez, ele inicia em QQVGA e mantém o rádio Wi-Fi desligado; QVGA oferece mais detalhe, mas pode reduzir a taxa de quadros.

1. Grave na placa a versão atual de `firmware/esp32_cam/esp32_cam.ino` e reinicie a ESP32-CAM.
2. Conecte em COM5 a 921600 bps e, em **Ajustes**, aplique QQVGA, 0 ms e compressão 63.
3. Clique em **Iniciar**. O painel mostra a taxa de quadros medida. Para a inspeção automática, prefira QVGA caso QQVGA não preserve detalhes suficientes.

Para localizar defeitos pequenos, use **QVGA ou maior** na câmera e selecione **960** em **Configurações e logs → Resolução de inferência do YOLO**. A resolução 1280 pode usar mais CPU/GPU. Regiões tracejadas laranja na análise são apenas suspeitas abaixo do limiar de confirmação; confira-as manualmente e não as trate como reprovação confirmada.

## 5. Usar a inspeção

- **Capturar:** obtém uma imagem da câmera; use a ação de inspecionar o frame quando quiser analisá-lo.
- **Inspeção automática:** exibe o vídeo e analisa o frame mais recente disponível, com análise limitada a 4 quadros/s. A estação suprime novas análises quando a aparência é praticamente igual à última peça registrada. Para forçar uma reavaliação, clique em **Inspecionar frame atual**; coloque a peça seguinte em posição visivelmente diferente para iniciar outro registro automático.
- **Inspeção por arquivo:** permite enviar uma foto existente pela estação ou pela área **Teste manual** em **Treinamento e IA**.
- **Histórico de inspeções:** consulta imagens, resultado, detecções e relatórios PDF.
- **Estatísticas e análises:** exibe indicadores calculados a partir das inspeções salvas.

Se não houver pesos YOLO treinados e ativos, o dashboard pode mostrar **INDETERMINADA**. O **Modo demonstração** serve para testar o fluxo; ele não substitui um modelo.

Neste projeto está ativo o protótipo **`prototipo_gemini_20261203`**. Ele foi treinado com imagens de defeitos geradas pelo Gemini e imagens boas da câmera. Atualize a página do navegador para carregar o modelo no dashboard e clique em **Iniciar** para avaliar a câmera.

## 6. Preparar imagens e treinar a IA
### Estado do protótipo atualmente ativo

O protótipo atual foi treinado por 30 épocas com 7 imagens em `train` e 3 em `val`, contendo 8 caixas de defeito. Duas imagens de validação são geradas e têm defeitos anotados; a terceira é uma captura boa da ESP32-CAM. Precision, Recall e mAP50 ficaram em **0,0**. Uma captura boa real foi classificada como APROVADA, mas isso não comprova que o modelo reconheça corretamente outros defeitos. Use-o apenas para experimentar a inspeção ao vivo; não trate os resultados como controle de qualidade confiável.


O modelo deste projeto detecta regiões de defeito. Por isso, marcar uma inspeção inteira como aprovada ou reprovada, por si só, não ensina ao YOLO onde está o defeito.

1. Reúna fotos reais e nítidas das peças, com a mesma câmera, distância e iluminação que serão usadas na inspeção. Inclua peças boas e peças com defeitos variados.
2. Acesse **Treinamento e IA → Dataset e anotações**.
3. Envie imagens e escolha o conjunto `train`, `val` ou `test`.
4. Informe a origem do lote como **Real fotografada**, **Sintética / gerada por IA** ou **Desconhecida**. A origem é salva em `dataset/source_metadata.json` e acompanha imagens aumentadas e divididas entre conjuntos.
5. Para cada imagem defeituosa, desenhe uma caixa justa ao redor de cada defeito visível, sem incluir a peça inteira ou grandes áreas sem defeito, e selecione a classe correta. Use caixas separadas para defeitos separados. Para uma imagem boa, deixe a lista de caixas vazia.
6. Confira a auditoria do dataset. O treino fica bloqueado até haver imagens separadas em `val`, incluindo ao menos uma imagem com defeito anotado. Separe também imagens reais para `test`; não use a mesma foto nem fotos quase idênticas em mais de um conjunto.
7. Em **Treinamento e métricas**, escolha o modelo base, ajuste épocas e tamanho de lote e clique em **Iniciar treinamento**.
8. Ao terminar, confira as métricas e, em **Versões de modelos**, confirme qual versão está ativa. Modelos treinados ficam marcados como experimentais; métricas com imagens sintéticas não são validação de produção.

Classes iniciais: `risco`, `trinca`, `amassado`, `deformacao`, `mancha` e `falha_acabamento`. Use imagens representativas do processo real; poucas fotos ou imagens geradas/sintéticas podem produzir um modelo que não generaliza para as peças da produção. Uma inspeção marcada manualmente no histórico não equivale a uma detecção feita pelo modelo.

## 7. Onde ficam os dados

- `data/smartvision_qc.db`: histórico e resultados das inspeções.
- `captures/original/` e `captures/analyzed/`: capturas e imagens marcadas.
- `dataset/images/` e `dataset/labels/`: imagens e anotações usadas pelo YOLO.
- `models/`: pesos e versões dos modelos treinados.
- `logs/smartvision_qc.log`: mensagens de diagnóstico.

Faça cópias de segurança dessas pastas antes de reinstalar ou mover o projeto.

## 8. Problemas comuns

| Sintoma | O que conferir |
|---|---|
| A porta COM não aparece | Cabo USB de dados, driver do conversor e Gerenciador de Dispositivos do Windows em **Portas (COM e LPT)**. |
| Não consegue conectar ou gravar | Feche Monitor Serial, Arduino IDE e qualquer outro programa que esteja usando a porta. Confira a COM selecionada. |
| Conectado, mas sem frames | Grave o firmware do projeto, confirme 921600 bps em operação, pressione RST e confira o cabo flat da OV2640 e a alimentação. Use **Iniciar** para começar a captura contínua. |
| Vídeo muito lento | Use QQVGA, pausa de 0 ms e compressão JPEG 63; clique em **Aplicar na câmera**. Confirme 921600 bps tanto no dashboard quanto no firmware. |
| `Falha ao obter framebuffer da OV2640` | Confira encaixe/orientação do flat da câmera e alimentação estável; reinicie a placa. |
| Resultado `INDETERMINADA` | Confira foco, iluminação e nitidez. Se não há modelo ativo, prepare o dataset e treine um modelo antes de usar inspeção real. |
| Treinamento indisponível | Corrija os erros da auditoria, anote caixas de defeitos e adicione amostras de validação. |
# Integração com o CNC Nuvem

O SMARTVISION continua salvando as inspeções localmente no SQLite mesmo quando a API CNC está indisponível. Inspeções em modo demonstração não entram na fila de envio.

## Configuração

1. Copie `.env.example` para `.env` na pasta principal do projeto.
2. Configure `CNC_API_TOKEN` com uma credencial de serviço fornecida pelo responsável pelo CNC. Não compartilhe nem versione esse token.
3. Após o backend CNC publicar o endpoint `POST /api/v1/quality/inspections` com o contrato acordado, altere `CNC_INTEGRATION_ENABLED=true`.
4. Reinicie o dashboard para carregar as variáveis. Em **Configurações e logs → Diagnóstico e logs**, use **Verificar API CNC** e acompanhe os estados da fila.

O worker busca a OP ativa em `GET /api/v1/rfid/current`, associa seu identificador à inspeção e envia o mesmo `inspection_id` em novas tentativas. A OP obtida fica congelada para preservar a associação durante retries. Se a fila não conseguir obter a OP em até 60 segundos após a inspeção, o envio automático é bloqueado em `ERRO` para evitar associação potencialmente incorreta. Erros transitórios ficam pendentes com espera crescente; erros de validação/autorização aparecem em `ERRO` e podem ser liberados pelo botão de reenvio após corrigir a causa.

## Situação do contrato

O endpoint por inspeção descrito no documento de integração ainda precisa ser implementado/publicado pelo backend CNC. A API consultada oferece resultados agregados por OP, que não carregam `inspection_id` nem os defeitos e a confiança de cada peça. O SMARTVISION não usa esse endpoint agregado para transmitir inspeções individuais, pois isso poderia duplicar contagens e perder os detalhes. Até o endpoint por peça existir e o token ser configurado, os resultados reais ficam preservados localmente e a fila informa que aguarda configuração/API.

O backend CNC deve aceitar o `inspection_id` como chave idempotente, validar `op_id` e a classificação e responder `200` ou `201` somente após persistir a inspeção. O suporte ao cabeçalho `Idempotency-Key` deve ser combinado com o responsável CNC.

## Acessar o dashboard de outro computador

A ESP32-CAM está conectada por USB/COM ao PC que executa o SMARTVISION. Por isso, o dashboard e o banco precisam continuar rodando nesse PC; hospedar somente o Streamlit na nuvem isolaria o sistema da câmera e do histórico local. O `start.py` agora mantém o servidor acessível apenas em `localhost`, e o Tailscale Serve fornece HTTPS apenas aos dispositivos autorizados no seu tailnet.

1. Instale o Tailscale no PC da câmera e nos computadores que terão acesso, pelo site oficial, e entre na mesma rede/conta Tailscale.
2. No PC da câmera, inicie o SMARTVISION normalmente com `iniciar_smartvision.bat` e deixe-o aberto.
3. Execute `acesso_remoto_tailscale.bat`. Se solicitado, autorize HTTPS para o tailnet. O comando mostrará o endereço privado `https://...ts.net`.
4. Em outro PC conectado à mesma rede Tailscale, abra esse endereço no navegador.

O PC da câmera precisa permanecer ligado, conectado à internet e com o dashboard aberto. O endereço só funciona para dispositivos autorizados no tailnet; não use Tailscale Funnel para expor este dashboard publicamente enquanto o aplicativo não tiver autenticação própria. Para encerrar o compartilhamento, rode `tailscale serve reset`.
