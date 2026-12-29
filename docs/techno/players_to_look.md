---
title: "AI Players to consider"
source: local-import
ingested: 2026-06-19
tags: []
type: article
compiled: false
---

# AI Players to consider

## [Anthropic](https://www.anthropic.com/)

Anthropic is an AI safety and research company developing Claude 2 LLM, a secure LLM for a wide range of tasks, from sophisticated dialogue and creative content generation to complex reasoning and detailed instruction. Support 100k token context (around 70k words). Claude can handle a variety of basic instructions and logical scenarios, including formatting outputs as desired, following if-then statements, and making a series of logical evaluations in a single prompt.

## [Deeplearning.ai](https://www.deeplearning.ai/)

Andrew Ng's company to educate on deep learning and anything related.

## [huggingface](https://huggingface.co/mistralai)

The open-source artificial intelligence platform and community hub where developers, researchers, and organizations share, discover, and deploy machine learning models, datasets, and applications.

Open sources library, like the transformers, diffusers, distiller... model hub, dataset hub, Spaces (A hosting service that lets users build and share interactive, browser-based AI demos and web apps (often built with Gradio or Streamlit) without needing local GPU hardware)

## [Mistral](https://mistral.ai)

French Startup to build mixture of experts based LLMs with open source offering. 

Their first mission was to bring AI to all developers, pushing for more open platforms and spreading the adoption of AI. They develop different model size, with open model approach (weights are shared).

2025+ the mission is to keep AI sovereignity and they develop turn key solutions, models, agents to their clients, on-premise, or within their private cloud. They are still active on [open weight models](https://huggingface.co/mistralai) and [Models description and benchmarks notes.](https://docs.mistral.ai/getting-started/models/)

Model can be fine tuned.

| model | type of usage |
| --- | --- |
| **Mistral Small** | Classification, Customer support, text gen. | 
| **Mistral 8x22B** | intermediate tasks that require moderate reasoning - like Data extraction, Summarizing a Document, Writing a Job Description, or Writing Product Descriptions |
| **Mistral Large** | Complex tasks that require large reasoning capabilities or are highly specialized - like Synthetic Text Generation, Code Generation, RAG, or Agents |

Mistral delivers docker image for the model. To run locally with [skypilot](https://skypilot.readthedocs.io/) or [Ollama](https://ollama.com/) and [docker compose](https://github.com/jbcodeforce/ML-studies/blob/main/e2e-demos/ollama-mistral/docker-compose.yaml).


???- info "SkyPilot"
    [skypilot](https://skypilot.readthedocs.io/) delivers a CLI to deploy batch job on cluster deployed on AWS or GCP. Cluster of EC2 machines are created dynamically, as well as security group, security key,... The concept of task is used to run ML job by requesting specific resources like TPU, GPU, disk... The resources are created in the user's cloud account. It  allows easy movement of data between task VMs and cloud object stores.

## Cohere summary

[Cohere](https://cohere.com) offers LLM products to deploy AI solutions with the enterprise.

#### Value proposition 

* Focus to solve problem with ML and AI
* Strong in NLP in different human's languages.
* Command LLMs are easy to customize and fine tune
* Strong on RAG, with Embeddings, Rerank products. Dedicated AI [research group](https://cohere.com/research). Support open science initiatives: **Aya** is a state-of-the-art multilingual open-source research model and dataset covering 101 languages.
* Use SaaS offering, with chat and playground: Playground allows developer to experience the power of LLM without coding a single line.
* Easy integration via SDK and APIs
* Scalable models

[Three main products](https://docs.cohere.com/docs/the-cohere-platform): Command for LLM, Embed, and Rerank.

#### Command-R

A LLM optimized for long-context task, and to support enterprise deployments using: 

* Advanced Retrieval Augmented Generation with citation to reduce hallucinations
* 128K context length
* Multilingual coverage in 10 key languages to support global business operations
* Tool Use to automate sophisticated business processes using single-step tool or multi-step tool like an agent

#### Embed

Embeddings can be used for estimating semantic similarity between two texts, choosing a sentence which is most likely to follow another sentence, or categorizing user feedback. Embed improves the accuracy of search, classification, clustering, and RAG results.
Cohere embedding associates each word with a vector of length 4096. It supports more than 100 languages.

#### Rerank

Rerank models sort text inputs by semantic relevance to a specified query. They are often used to sort search results returned from an existing search solution. 
Rerank is used to inject the intelligence of a language model into an existing search system.

#### References

* [Product documentation](https://docs.cohere.com/docs/the-cohere-platform).
* [LLM university on youtube](https://www.youtube.com/playlist?list=PLLalUvky4CLIpL4PkbTyf9DeXxJaZzEgU)
* [Transformer model](https://docs.cohere.com/docs/transformer-models)
* [Attention explained - Youtube - Luis Serrano](https://www.youtube.com/watch?v=j10yrR6PPfg&t=0s)

## [Together.ai](https://www.together.ai/) 

AI app platform for AI native startups and companies developing apps that need GPUs, from training to inference.

Serve [open weight models](https://www.together.ai/pricing) in serverless platform.

Useful page to see [Models](https://www.together.ai/models) capabilities.

## [outsystems](https://www.outsystems.com/)

Low-code no-code platform with new AI agents builder.

## [fireworks.ai](https://fireworks.ai)

[An inference platform to server multi-modal AI models](https://readme.fireworks.ai/docs/quickstart) with fine tuning capability too (using LoRA). Here are the [supported models](https://readme.fireworks.ai/docs/fine-tuning-models#supported-base-models).

FireAttention is a custom CUDA kernel, optimized for Multi-Query Attention models (Mixtral is one of them).

[Serving Open Source Models- Blog](https://blog.fireworks.ai/fireattention-serving-open-source-models-4x-faster-than-vllm-by-quantizing-with-no-tradeoffs-a29a85ad28d0), with mixtral model 4x time speed improvement than other OSS. FP8 shrinks model size 2x, it allows for more efficient deployment. Combined with memory bandwidth and FLOPs speed-ups this results in 2x improvement of the effective requests/second. 

## [WorkHelix](https://www.workhelix.com/)

Help assessing a company’s Generative AI opportunity. The software constantly scans 450M+ publicly available data points across 3,000+ jobs and 70,000 work activities to answer questions such as how big of a productivity boost can Generative AI bring to the organization?.

## [bearing.ai](https://bearing.ai/)

Starting January 2023, all shipping companies must comply with the Carbon Intensity Indicator, and Bearing.ai helps predict CII rating with extreme accuracy and make data-backed decisions to bring every vessel into compliance. It used Deep learning AI and no-code solution.
Understand vessel performance, and optimize fuel consumption taking into account vessel, route and weather data.

## Amorai

Amorai is a health and wellbeing company that harnesses AI to enhance real-world relationships. It offers personalized coaching exercises, primarily crafted and curated for Gen Z. Structured as a vertical AI product, the app builds on LLM (large language model) technology, has a subscription business model.

## [Workera](https://workera.ai/)

Use AI to assess team's skill in an enterprise, for business transformation. Get skill related data,  to help drive assessment and learning plan.

## [SpeechLab](https://www.speechlab.ai/)


Generative AI models for multi-speaker, multi-language text-to-speech, speech recognition, speaker labeling, source audio separation and machine translation.

## [Esteam.ai](https://www.esteam.ai/)

help assess and teach children to read independently.

## Common Sense

nonprofit organization dedicated to improving the lives of all kids and families by providing the trustworthy information, education, and independent voice

## [Netail.ai](https://netail.ai)

Netail focuses on Retail & CPG domain to develop AI based solution.


## (kira*)learning

Kira Learning is transforming computer science and AI education for K-12 learners.

## [ValidMind](https://validmind.com/)

Model Risk Management with AI

## [Woebot Health](https://woebothealth.com/)

Woebot is at the heart of an AI-powered platform that systematically builds interventions for specific intended uses and patient populations.

## [Echelon.ai](https://echelon.ai/)

 Leveraging advanced AI algorithms and communication protocols, enabling the drones to collaborate in real-time.
* identify and track objects in real-time: surveillance, search and rescue, and inspection with greater accuracy and efficiency.
* autonomous flight control system


## [Credo.ai](https://Credo.ai)

Credo AI is the intelligence layer for AI projects across your organization. Track, assess, report, and manage AI systems you build, buy, or use to ensure they are effective, compliant, and safe.

## [Landing.ai](https://landing.ai/)

visual prompting product for computer vision AI projects.



