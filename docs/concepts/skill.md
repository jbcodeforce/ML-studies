---
title: "The data scientist skill set"
source: local-import
ingested: 2026-06-19
tags: []
type: article
compiled: false
---
# Data Engineering and AI Skill set

## The data scientist skill set

The following items come from different sources, and grouped in question and answer format. The sources:

* [See Udemy blog for what skills to have to become a data scientist.](https://blog.udemy.com/what-skills-do-you-need-to-become-a-data-scientist/)
* [14 Data Science Projects From Beginner to Advanced Level.](https://blog.udemy.com/data-science-projects)
* LinkedIn blogs and posts

The five important categories are: 1/ Mathematics, 2/ Statistics, 3/ Python, 4/ Data visualization, 5/ Machine learning (including deep learning).

???- question "Explain supervised vs unsupervised"
    Supervised means; build a model from labeled training data. With unsupervised, developers do not know upfront the outcome variable. [read more in this section >> ](../ml/index.md#supervised-learning)

???- question "Explain the bias-variance tradeoff"
    Bias measures how far off the predictions are from the correct values in general. Variance measures the consistency (or variability) of the model prediction. One way of finding a good bias-variance tradeoff is to tune the complexity of the model via [regularization](./index.md/#regularization). [Read more  on variance >> ](./index.md#variance). Perform [cross-validation]() with hyperparameter tuning.

???- question "Provide examples of regularization techniques"
    The regularization techniques are L1 regularization (Lasso), L2 regularization (Ridge), and elastic net regularization.  [See regularization section](./index.md#regularization).

???- question "Overfitting / underfitting"
    Overfitting is a common problem in machine learning, where a model performs well on training data but does not generalize well to unseen data. [Read more in fitting section](./index.md#fitting)

???- question "What are the steps involved in the machine learning pipeline?"
    A typical machine learning pipeline involves several steps, which can be summarized as:

    1. Define the problem
    1. Collect and Prepare Data: Gather, clean and preprocess it to make it suitable for machine learning. This can include tasks such as data wrangling, feature engineering, and data splitting.
    1. Select a Model 
    1. Train the Model: Use the training data to train the model, adjust the model's parameters to minimize the prediction errors.
    1. Evaluate the Model on test data using metrics such as accuracy, precision, recall, and F1 score.
    1. Optimize the Model by tuning hyperparameters, adding or removing features, or trying different models.
    1. Deploy the Model and monitor the model performance to maintain high-quality predictions over time.

???- question "Compare and contrast classification and regression algorithms"
    **Classification** algorithms are used to predict categorical labels or class labels. **Regression** algorithms are used to predict continuous values.

???- question "What are the evaluation metrics commonly used?"
    Accuracy, Precision  and recall, F1-Score, MSE, Root MSE, R-squared, Area Under the ROC Curve, MAP,... See [this section](./index.md/#common-performance-metrics-used)

???- question "What is cross-validation, and why is it important in machine learning?"
    Split your data into training and validation sets. Use techniques like k-fold cross-validation to assess the model's performance across different hyperparameter values. Iterate through different regularization strengths and evaluate the model's performance metrics (e.g., accuracy, mean squared error) to find the optimal balance between bias and variance.

???- question "How does feature selection impact machine learning models? Discuss different feature selection methods."
    Feature selection helps 1/ **reducing overfitting**, which occurs when there is noise in the training data, 2/ improve the **interpretability** of the model by identifying the most important features that contribute to the prediction, 3/ reduce the computational **cost of training** and using the model, 4/ improve the **accuracy** of the model by reducing the noise in the data.

    **Different feature selection methods:**

    * **Filter** methods involve selecting features based on their statistical properties, such as correlation with the target variable or variance. These methods are computationally efficient and can be used as a preprocessing step before training the model.
    * **Wrapper** methods involve selecting features based on their impact on the performance of the model. These methods use a search algorithm to find the subset of features that maximizes the performance of the model. Wrapper methods can be computationally expensive, but they can often lead to better performance than filter methods.
    * **Embedded** methods learn which features are important while training the model. Examples of embedded methods include LASSO (Least Absolute Shrinkage and Selection Operator) and Ridge Regression.
    * **Ensemble** methods involve combining multiple feature selection methods to select a subset of features. These methods can be more robust than individual methods and can lead to better performance. Examples of ensemble methods include recursive feature elimination and random forests.


## AI discussions

The goal of this section is to get a set of content to support deeper discussions around Gen AI, during chit-chat or interviews.

See also the structured learning path in [Guide for AI](../guide_for_ai.md) (Phases 4–5 cover Gen AI and agentic systems).

### 1. Explain LLM fundamentals

Cover the high-level workings of models like GPT-3, including transformers, pre-training, fine-tuning, etc.

* [General LLM introduction](../genAI/index.md/#introduction)
* [Transformer and GPT-3 summary](../genAI/index.md/#transformer-architecture)
* [How LLM pre-training is done](../genAI/index.md/#pre-training-process)
* [How to fine tune existing model](../genAI/index.md/#model-fine-tuning)
* [How RAG works](../genAI/rag.md)
* [Embeddings and NLP processing](../ml/nlp.md#embedding)
* [Inference parameters (temperature, top-p)](../genAI/index.md/#common-llm-inference-parameters)

???- code "Code samples (src/)"
    | Example | Path | Purpose |
    | --- | --- | --- |
    | OpenAI API client | [openai_api.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/openai_api.py) | Direct OpenAI API usage without LangChain. See [OpenAI readme](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/Readme.md) |
    | First LangChain chain | [first_openai_lc.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/first_openai_lc.py) | Basic chain; illustrates knowledge cut-off / hallucination |
    | OpenAI retrieval | [openai_retrieval_lc.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/openai_retrieval_lc.py) | Crawl docs, FAISS vector store, retriever chain |
    | HuggingFace embeddings | [embeddings_hf.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/rag/embeddings_hf.py) | Embedding model usage |
    | Bedrock access | [test_bedrock_access.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/bedrock/test_bedrock_access.py) | AWS Bedrock client setup |
    | Ollama local LLM | [llama_lc.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/ollama/llama_lc.py) | Local model via Ollama. See [Ollama readme](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/ollama/README.md) |

### 2. Discuss prompt engineering

Talk through techniques like demonstrations, examples, and plain language prompts to optimize model performance.

* [Prompt Engineering](../genAI/prompt-eng.md)
* [Zero-shot and few-shot prompting](../genAI/prompt-eng.md/#prompting-techniques)
* [Chain of Thought (CoT)](../genAI/prompt-eng.md/#chain-of-thought)
* [Prompt chaining and Tree of Thoughts](../genAI/prompt-eng.md/#prompt-chaining)
* [Automatic Prompt Engineering (APE)](../genAI/prompt-eng.md/#automatic-prompt-engineering)
* [ReAct prompting](../coding/langgraph.md#reasoning-and-acting-react-implementation)

???- code "Prompt engineering code (src/ and e2e-demos/)"
    | Example | Path | Purpose |
    | --- | --- | --- |
    | CoT with Bedrock | [test_bedrock_cot.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/bedrock/test_bedrock_cot.py) | Chain-of-thought prompts; sample inputs in [cot3.txt](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/bedrock/cot3.txt) |
    | Program-Aided Language | [test_pal_with_claude.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/bedrock/test_pal_with_claude.py) | PAL prompting with Claude on Bedrock |
    | Prompt builder graph | [prompt_builder_graph.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/langgraph/prompt_builder_graph.py) | LangGraph prompt construction |
    | Customer response | [response_to_unhappy_customer.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/text_generation/response_to_unhappy_customer.py) | Domain-specific prompt for text generation |
    | Model evaluation | [evaluation.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/evaluation.py) | Assess and compare prompt / model outputs |
    | Critical thinking prompt | [think_deeply/](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/think_deeply/) | 5-stage thinking framework demo. See [e2e readme](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/README.md#think-deeply) |

### 3. Share LLM project examples

Walk through hands-on experiences leveraging models like GPT-3, Langchain, or Vector Databases.

* [Review RAG positioning, architecture](../genAI/rag.md)
* [Advanced RAG techniques](../genAI/rag.md) (multi-query, fusion, HyDE)
* [LangChain overview](../coding/langchain.md)
* [LangGraph agent patterns](../coding/langgraph.md)

???- code "RAG and Q&A projects"
    | Example | Path | Purpose |
    | --- | --- | --- |
    | Streamlit RAG demo | [qa_retrieval/Main.py](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/qa_retrieval/Main.py) | RAG impact on response quality using Lilian Weng agent blog |
    | Build vector store | [build_agent_domain_rag.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/rag/build_agent_domain_rag.py) | Index Lilian Weng multi-agent blog into ChromaDB |
    | Query domain store | [query_agent_domain_store.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/rag/query_agent_domain_store.py) | Chat against persisted vector store |
    | Multiple queries RAG | [multiple_queries_rag.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/rag/multiple_queries_rag.py) | Multi-query retrieval expansion |
    | RAG fusion | [rag_fusion.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/rag/rag_fusion.py) | Reciprocal rank fusion across queries |
    | RAG HyDE | [rag_hyde.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/rag/rag_hyde.py) | Hypothetical document embeddings |
    | Adaptive RAG | [adaptive_rag.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/langgraph/adaptive_rag.py) | LangGraph adaptive retrieval routing |
    | QA pipeline | [qa-pipeline.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/qa/qa-pipeline.py) | Bedrock + ChromaDB Q&A chain |
    | Chat with PDF | [chat_with_pdf/app.py](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/chat_with_pdf/app.py) | End-to-end PDF Q&A app |
    | RAG readme | [rag/README.md](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/rag/README.md) | Index of all RAG examples |

???- code "Agentic project examples"
    | Example | Path | Purpose |
    | --- | --- | --- |
    | Agno overview | [agno.md](../genAI/agno.md) | Agno SDK patterns and documentation |
    | Agno studies | [code/agents/agno/](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/agno/) | Agents with Ollama, tools, knowledge, workflows |
    | Deep researcher | [deep_researcher/](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/agno/deep_researcher/) | Multi-agent research workflow. See [README](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/agno/deep_researcher/README.md) |
    | LLM wiki agent | [llm-wiki/](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/agno/llm-wiki/) | RAG over a personal wiki with Agno |
    | ReAct LangGraph | [react_lg.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/langgraph/react_lg.py) | ReAct agent with chain-of-thought prompt |
    | Agent with tools | [openai_agent.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/openai_agent.py) | Tool calling with retriever and Tavily search |

### 4. Stay updated on research

Mention latest papers and innovations in few-shot learning, prompt tuning, chain of thought prompting, etc.

* [Few-shot and zero-shot prompting](../genAI/prompt-eng.md/#prompting-techniques) — in-context learning without weight updates
* [Instruction tuning](../genAI/prompt-eng.md) — fine-tuning on task instructions rather than per-task datasets
* [Chain of Thought](../genAI/prompt-eng.md/#chain-of-thought) — intermediate reasoning steps; code in [test_bedrock_cot.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/bedrock/test_bedrock_cot.py)
* [Tree of Thoughts](../genAI/prompt-eng.md/#tree-of-thoughts) — search over reasoning paths
* [Agentic AI](../genAI/agentic.md) — planning, memory, tools, multi-agent patterns
* [Agno framework notes](../genAI/agno.md)
* [Model Context Protocol (MCP)](../genAI/mcp.md) — standardized tool integration for assistants

### 5. Dive into model architectures

Compare transformer networks like GPT-3 vs Codex. Explain self-attention, encodings, model depth, etc.

* [Transformer architecture](../genAI/index.md/#transformer-architecture) — attention, embeddings, positional encoding, decoder-only vs encoder-decoder
* [Encoder-decoder and generative models](../genAI/index.md/#introduction) — three transformer types
* [Transfer learning and fine-tuning](../ml/deep-learning.md#transfer-learning) — reusing pre-trained weights (CV and NLP)
* [Deep learning foundations](../ml/deep-learning.md) — CNNs, training loops, pre-trained model usage
* [PyTorch computer vision](https://github.com/jbcodeforce/ML-studies/tree/main/src/code/computer-vision/) — CNN training with [fashion_cnn.py](https://github.com/jbcodeforce/ML-studies/tree/main/src/code/computer-vision/fashion_cnn.py)
* [Distributed training (DDP)](../coding/ddp.md) — multi-GPU training; references minGPT fine-tuning

### 6. Work with Skills

Skills package reusable agent capabilities (prompts, tools, workflows) for AI coding assistants and orchestration platforms.

* At startup, an agent only reads a tiny piece of metadata (the skill's description). It doesn't load the heavy instructions or assets until it explicitly decides the skill is relevant to the user's task.
* A standard skill is packaged as a self-contained folder:
    ```sh
    my-specialized-skill/
    ├── SKILL.md          # Core specification, triggers, & instructions
    ├── scripts/          # Deterministic executable scripts (Python, Bash, etc.)
    └── templates/        # Boilerplate files, assets, or reference docs
    ```
* It may be good practices to develop a git repository to share skills between team members, or on specific subject.
* [A Flink tools and Skills project](https://github.com/jbcodeforce/flink-tools-for-agents/) illustrates thes development of skills around CLIs.
* As each AI harness has its own skill folder, it may be relevant to have tools that creates symlinks from every skill directory into a target skills folder. [See link-skills.sh](https://github.com/jbcodeforce/flink-tools-for-agents/blob/main/scripts/link-skills.sh)
* The `SKILL.md` file includes:
    * **YAML Frontmatter (The Metadata):** Located at the very top of the file. You must provide a crisp `name` and a hyper-focused `description`. Treat this description like regex for the agent's brain—it acts as the trigger condition (Zhang, n.d.).
    * **The Procedural Body:** Written in standard Markdown. This is where you lay out the multi-step, phased workflows, conditional logic, and specific tool execution expectations for the agent (Chen, n.d.).
    * **Specification Tip:** If your description is too broad, the agent will trigger it mistakenly; if it's too narrow, the agent won't reuse it when a slightly different task arises. Striking a balance is key.
* Implement Execution Best Practices:
    * If a step in your workflow requires zero improvisation (e.g., parsing a specific CSV format or calling an internal API), do not write natural language instructions for it. Put it in a script inside the `/scripts` directory and instruct the agent to execute it.
    * **Prevent Plan Drift:** Under small variations, language models inherently want to change up step orders or alter tool arguments. Use clear, sequential step boundaries in your `SKILL.md` to force the agent into a predictable execution loop: *Gather context -> Take action  -> Verify results*.
    * As agents advance, they often branch into parallel sub-agents. Ensure your skill scripts do not cause state collisions if invoked simultaneously.
* Validation & Continuous Evaluation: 
    * Use basic linting to ensure your YAML frontmatter fields are complete and structure layouts comply with standard skill formats.
    * Transition to running paired simulation trials where you evaluate agent trajectories *with* the skill versus a baseline *without* the skill. This is how you objectively measure skill checking if it genuinely improves efficiency, accuracy, and safety.

[Anthropic's agentic Claude Code tool](https://code.claude.com/docs/en/overview) is a specific, very efficient, harness for software development. It runs in the terminal. It supports Skills, in `.claude/skills` folder.
* [Claude Code plugins and skills](../techno/claude/index.md)

* ["Skills Are the New Apps– Now It’s Time for Skill OS" - Le Chen and co](https://www.preprints.org/manuscript/202602.1096)
* [Agentic Continuous Evaluation of Skills (ACES) kevin C](https://openreview.net/forum?id=cf92xtZK47)
* [SkillComposer: Learning to Evolve Agent Skills for Specification and Generalization](https://arxiv.org/abs/2606.06079)

### 7. Discuss fine-tuning techniques

Explain supervised fine-tuning, parameter efficient fine tuning, few-shot learning, and other methods to specialize pre-trained models for specific tasks.

* [Model fine-tuning overview](../genAI/index.md/#model-fine-tuning) — when to fine-tune vs RAG vs prompt engineering
* [Transfer learning](../ml/deep-learning.md#transfer-learning) — load pre-trained weights, adapt to custom data
* [NLP embeddings and fine-tuning](../ml/nlp.md) — document-level embedding training
* [Few-shot prompting](../genAI/prompt-eng.md/#prompting-techniques) — in-context examples without weight updates
* [Instruction tuning](../genAI/prompt-eng.md) — alignment via instruction datasets (RLHF)
* [RAG vs fine-tuning tradeoffs](../genAI/rag.md) — cost, quality, and skill requirements
* [Resume tailoring demo](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/resume_tuning/) — prompt-based specialization to a job description (not weight fine-tuning, but illustrates task adaptation)

### 8. Demonstrate production engineering expertise

From tokenization to embeddings to deployment, showcase your ability to operationalize models at scale, and monitoring model inference.

* [OpenAI streaming and deployment](../genAI/openai.md) — API patterns for production
* [Feature stores](../techno/feature_store.md) — Feast and FeatureForm for ML serving
* [Methodology for AI projects](../methodology/index.md) — scoping, risk, and team skills

???- code "Production-oriented examples"
    | Example | Path | Purpose |
    | --- | --- | --- |
    | FastAPI streaming server | [web_server_wt_streaming.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/web_server_wt_streaming.py) | Streaming chain/agent behind HTTP |
    | Async streaming | [async_stream.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/async_stream.py) | Async OpenAI streaming client |
    | Model evaluation | [evaluation.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/evaluation.py) | Output quality assessment |
    | AgentOS | [first_agent_os.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/agno/first_agent_os.py) | Agno production agent server |
    | LiteLLM proxy + Prometheus | [claude_code_liteLLM/](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/claude_code_liteLLM/) | LLM gateway with monitoring. See [README](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/claude_code_liteLLM/README.md) |
    | Streaming demo | [streaming-demo/](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/streaming-demo/) | LangGraph streaming UI |
    | Feast feature store | [feast/](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/feast/) | Feature repo and serving examples |
    | FeatureForm | [featureform/](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/featureform/) | Feature definitions and training pipeline |
    | DDP multi-GPU | [multi_gpu_ddp.py](https://github.com/jbcodeforce/ML-studies/tree/main/src/code/deep-learning/ddp/multi_gpu_ddp.py) | Distributed PyTorch training |
