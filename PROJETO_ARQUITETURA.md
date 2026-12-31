# 📑 Planejamento & Arquitetura: Vision IA 2026

## 1. O Problema
**O que quero resolver?**
Monitorar e contar objetos/pessoas em tempo real usando Visão Computacional, resolvendo a necessidade de controle de lotação em espaços físicos de forma automatizada.

**Por que?**
Estudar a integração de processamento de imagem com persistência de dados e automação no Linux, criando uma solução que seja leve, escalável e de fácil consulta via Web.

## 2. Requisitos Iniciais (Hardware & Software)
* **SO:** Linux (Ubuntu/Debian com suporte a X11/Wayland).
* **Hardware:** Webcam integrada ou USB.
* **Linguagem:** Python 3.12+
* **Bibliotecas Base:**
    * `OpenCV`: Processamento de imagem.
    * `Flask`: Interface Web/Dashboard.
    * `Threading`: Processamento paralelo.

## 3. Arquitetura do Sistema (Final)
Para a interface web não atrasar o processamento da câmera, o sistema usa duas threads:

1. **Thread principal:** abre o navegador depois de verificar a porta 5000 e então executa a visão (captura, MOG2, contagem e logs).
2. **Thread do servidor:** Flask servindo o Dashboard em `0.0.0.0:5000`.

## 4. Fluxo de Dados Realizado
1. **Captura:** Leitura de frames via OpenCV.
2. **Tratamento:** Aplicação de máscaras de fundo e filtros de contorno.
3. **Rastreamento:** Identificação de IDs e contagem apenas quando há cruzamento da linha.
4. **Persistência:** Registro de eventos em CSV e salvamento de fotos em caso de entrada/saída.
5. **Dashboard:** Atualização em tempo real das variáveis globais consumidas pelo Flask.

## 5. Stack Tecnológica
* **Linguagem:** Python 3.12 (o binário v1.0.0 foi gerado com 3.13)
* **Visão Computacional:** OpenCV (MOG2 Background Subtraction + Centroid Tracking)
* **Web Framework:** Flask
* **Distribuição:** PyInstaller (Executável Standalone)
