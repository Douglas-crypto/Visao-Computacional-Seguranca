# Vision IA - Sistema de Monitoramento e Contagem

Sistema de Visão Computacional de alta performance desenvolvido para monitoramento de fluxo de pessoas/objetos em tempo real, integrando processamento de imagem e interface web.

## Funcionalidades Principais

* **Contagem Bidirecional:** Identifica entradas e saídas através de uma linha virtual inteligente.
* **Dashboard Web Real-time:** Interface moderna via Flask para acompanhamento remoto.
* **Arquitetura Multithreading:** Garante que a captura da câmera e o servidor web rodem de forma independente e sem atrasos.
* **Alertas Inteligentes:** Notificações por voz (Linux `spd-say`) e alarmes sonoros.
* **Persistência de Dados:** Geração automática de logs em CSV e capturas de tela dos eventos detectados.

## Como Usar

**Você precisa de:** um computador com Linux (Ubuntu ou Debian) e uma webcam. Não funciona direto no Windows.

### Opção 1: programa pronto (não precisa instalar Python)
1. Acesse a [página de Releases](https://github.com/Douglas-crypto/Visao-Computacional-Seguranca/releases) e baixe o arquivo `VisionIA` da versão mais recente.
2. Abra o **Terminal** (`Ctrl + Alt + T`).
3. Entre na pasta onde o arquivo foi baixado (normalmente `Downloads`):
```bash
cd ~/Downloads
```
4. Dê permissão para o arquivo ser executado (só na primeira vez):
```bash
chmod +x VisionIA
```
5. Inicie o programa:
```bash
./VisionIA
```

**O que deve acontecer:** abre uma janela com a imagem da câmera e uma linha no meio, e o painel abre no navegador em `http://localhost:5000`. Para sair, clique na janela da câmera e aperte `q`.

> A versão v1.0.0 tem um erro na contagem, já corrigido no código-fonte. Até sair uma versão nova, use a Opção 2.

### Opção 2: pelo código-fonte
No Terminal, um comando de cada vez:
```bash
sudo apt install git python3-venv
git clone https://github.com/Douglas-crypto/Visao-Computacional-Seguranca.git
cd Visao-Computacional-Seguranca
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/capture.py
```

## Como funciona a contagem
Quem cruza a linha de cima para baixo na imagem conta como entrada. De baixo para cima conta como saída.

## Para desenvolvedores
Para gerar o executável, dentro da pasta do projeto e com o ambiente `venv` ativado:
```bash
pip install pyinstaller
pyinstaller --onefile --name VisionIA src/capture.py
```

O arquivo é criado em `dist/VisionIA`.

### Pendências
- Validar a contagem com webcam e pessoas reais.
- Publicar uma release com o executável atualizado.
- Exibir mensagem de erro clara quando não houver câmera.
- Evitar que fotos do mesmo segundo se sobrescrevam.
- Proteger o painel web com senha.
