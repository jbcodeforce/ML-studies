# Domain Map

## Contexts

- [Agents & LLM](./code/agents/GLOSSARY.md): Agents, large language models, and retrieval-augmented demos built on local or remote model servers; owns the agent, tool, retrieval and embedding vocabulary used by the Agno, LangChain, LangGraph and end-to-end demos.
- [Statistics & EDA](./code/statistics/GLOSSARY.md): Classical statistics and exploratory data analysis: distributions, moments, correlation and hypothesis tests.
- [Classical ML](./code/classical-ml/GLOSSARY.md): Classical supervised and unsupervised machine learning: perceptrons, regression, classification, clustering and time-series models.
- [Deep Learning & Computer Vision](./code/deep-learning/GLOSSARY.md): Neural networks and image models: training, architectures, dataloaders and transfer learning.
- [NLP & Text](./code/nlp/GLOSSARY.md): Natural language processing over text: tokenisation, term weighting and document classification.

## Relationships

- **Agents & LLM → Classical ML**: retrieval and classification demos reuse the classical machine-learning vocabulary defined in the Classical ML context.

## docs

The docs folder should map the domains.