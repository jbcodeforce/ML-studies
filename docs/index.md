---
title: "AI and Machine Learning Studies"
source: local-import
ingested: 2026-06-19
tags: []
type: article
compiled: false
---

# AI and Machine Learning Studies

???+ info "Update"
    * Updated 12/2026: Add time series studies. Remove most of the langchain content.
    * Created 2017

Welcome to this repository for machine learning, deep learning, and Generative AI using Python and other cutting-edge technologies! Here, you will find notes, code samples, and Jupyter notebooks, carefully curated from various reputable sources such as IBM labs, Google, AWS, Kaggle, Coursera, Udemy courses, books, and insightful websites.

This is becoming almost like a virtual book :smile:

<figure markdown="span">
  ![Book cover](./diagrams/ai_book_cover.drawio.png)
  <figcaption>A Body of Knowledge about AI driven solutions</figcaption>
</figure>


## Multiple AI flavors

With the deployment of Generative AI, the term AI needs to be more specific, and all four flavors are useful to address a business problem:

1. **Symbolic AI**: expert systems and knowledge graphs that represent human knowledge with rules and semantic relationships. To understand business rule systems, I recommend reading [Agile Business Rules Development, by Hafedh Mili and J. Boyer](https://link.springer.com/book/10.1007/978-3-642-19041-4), together with [this summary of the ABRD methodology](https://jbcodeforce.github.io/methodology/abrd/).
1. **Analytical AI**: machine-learned models built from data, and analytical algorithms, used to solve analytical tasks such as classification, clustering, predictive scoring, or evaluation. The first neural networks were used to improve classification of unstructured data like images and text.
1. **Generative AI**: generates new content (text, image, audio) from a large existing corpus of human-created unstructured data. It uses deep learning, NLP, the transformer architecture, image recognition, voice recognition...
1. **JEPA**: Joint Embedding Predictive Architecture (JEPA) is a self-supervised AI framework proposed by Yann LeCun to build machines that understand the physical world with human-like common sense. Instead of generating raw pixels or tokens like LLMs or diffusion models, JEPA predicts missing information inside an abstract representation space.

## The AI/ML Market

By 2030, AI/ML is expected to be a $300B market. Every company is already using AI/ML or is considering using it in the very short term. 2023 illustrated that AI is becoming a major industry revolution with the arrival of Generative AI. Some of the main business drivers include:

* Make **faster decisions** by extracting and analyzing data from unstructured documents, voice and video records, transcripts...
* Generate and operationalize **predictive and prescriptive insights** to make decisions at the right time.
* Create new content, ideas, conversations, stories, summaries, images, videos, or music from questions or suggestions (Generative AI).
* Code decisions with inference rules to express domain and expert knowledge.
* ML helps when developers do not know all the rule conditions. Decision trees can be discovered from data.
* Deep learning can adapt to changes in the environment and address new scenarios.
* Discover analytic insights within large datasets.

The stakeholders interested in AI/ML are CTOs, CPOs, data scientists, and business analysts who want to derive decisions from data and improve their business processes.

## A Learning Roadmap

To follow a [guided training roadmap, see this dedicated chapter](./concepts/guide_for_ai.md) or use the different top level menus.

## Why Hybrid Cloud?

Enterprises use data as their main asset to derive empirical decisions, and for that they are adopting big data techniques, which means high volume, high variety, and high velocity.

In most enterprises, data is about customers' behaviors and comes from different sources like clickstreams, shopping cart content, transaction history, historical analytics, IoT sensors, etc.

Big data needs elastic storage and distributed, elastic computing resources. Cloud adoption is really driven by access to elastic resources, pay-as-you-go pricing, and value-added managed services.

Private data can stay on on-premises servers close to the applications reading the data. Analytics data pre-processing can anonymize data and remove PII before uploading to cloud storage. Cloud storage is used to store the large datasets required for training machine learning models, taking advantage of its scalability and performance. So a hybrid cloud strategy is key to supporting the growing adoption of AI and ML solutions.

Model training runs as batch processing, for a few minutes to a few days, and resources can then be released. It makes little sense to buy expensive hardware as CAPEX for machine learning when cloud computing can be used.

Most Generative AI models and LLMs are deployed as SaaS with API access.

## Data Science major concepts

Data scientists perform three types of tasks:

1. Preparing data to run a model (gathering, cleaning, integrating, transforming, filtering, combining, extracting, shaping...).
2. Running the machine learning model, tuning it, and assessing its quality.
3. Communicating the results.

With the adoption of Feature Store technologies, data scientists also prepare features for reusability and governance. 2026 sees also the adoption of data streaming architecture, with [the streamhouse](https://jbcodeforce.github.io/flink-studies/architecture/streamhouse/) which means data engineers may prepare silver and gold records in streamhouse, to better share their data analytics products.  

### Analytics

Statistical inference draws conclusions about a population from sample data using one of two key methods:

* Hypothesis tests.
* Confidence intervals.

But the truth wears off: previous analyses done on statistical data become less true over time. Analytics needs to be a continuous process.

#### Hypothesis tests

The goal of a hypothesis test is to compare an experimental group to a control group. There are two types of results:

* **H0**, the null hypothesis: there is no difference between the groups.
* **Ha**, the alternative hypothesis: there is a statistically significant difference between the groups.

The bigger the number of cases (the study size), the more statistical power we have, and the better the results we can expect.

We do not know whether the difference between two treatments is just due to chance, but we can calculate the odds that it is. This is the **p-value**.

Statistics does not apply well to the large-scale inference problems that big data brings. Big data gives more spurious results than small datasets.

The curse of big data is that when we search for patterns in very large datasets with billions or trillions of data points and thousands of metrics, we are bound to identify coincidences that have no predictive power.

### Big data processing with Map-Reduce

One of the classical approaches to run analytics on big data is the map-reduce algorithm, which can be summarized as:

* Split the dataset into chunks and process each chunk on a different computer; a chunk is typically 64 MB.
* Each chunk is replicated several times on different racks for fault tolerance.
* When processing a huge dataset, the first step is to read from a distributed file system and split the data into chunk files.
* Then a record reader reads records from the files and runs the `map` function, which is customized for each problem to solve.
* The combine operation identifies `<key, value>` pairs with the same key and applies a combine function, which should have the associative and commutative properties.
* The output of the map function is saved to local storage, then the `reduce` task pulls the records per key from local storage, sorts the values, and calls the last custom function: reduce.

<figure markdown='span'>
![](./images/map-reduce-1.png){ width=900 }
<figure>

* The system architecture is based on shared-nothing, as opposed to shared file system or shared memory approaches.
* Massive parallelism runs on thousands of computers, where jobs run for many hours. The failure rate of such jobs is high, so the algorithm should tolerate failures.
* If the mean time between failures of a given server is 1 year, then with 10,000 servers we have a likelihood of around one failure per hour.
* Distributed file systems handle very large files (TB and PB). Different implementations exist: Google FS or Hadoop DFS.

Hadoop used to be the map-reduce platform; now [Apache Spark](https://spark.apache.org/) or [Apache Flink](https://flink.apache.org/) are commonly used as a replacement.

Read my own [Spark studies](https://jbcodeforce.github.io/spark-studies/) and [Flink studies](https://jbcodeforce.github.io/flink-studies/).

## Books and other sources

Content is based on the following sources:

* [Python Machine learning - Sebastian Raschka's book](https://www.amazon.com/Python-Machine-Learning-Sebastian-Raschka/dp/1783555130/ref=asc_df_1783555130/?tag=hyprod-20&linkCode=df0&hvadid=312140868236&hvpos=1o7&hvnetw=g&hvrand=12056535591325453294&hvpone=&hvptwo=&hvqmt=&hvdev=c&hvdvcmdl=&hvlocint=&hvlocphy=9032152&hvtargid=pla-406163981473&psc=1).
* [Collective intelligence - Toby Segaran's book](https://www.amazon.com/Programming-Collective-Intelligence-Building-Applications/dp/0596529325/ref=sr_1_2?crid=1UBVCJKMM17Q6&keywords=collective+intelligence&qid=1553021611&s=books&sprefix=collective+inte%2Cstripbooks%2C236&sr=1-2).
* [Stanford Machine learning training - Andrew Ng](https://www.coursera.org/learn/machine-learning).
* [Machine Learning University](https://mlu.corp.amazon.com/course-catalog/)
* [arxiv.org](https://arxiv.org): academic papers on science subjects.
* [Dive into deep learning book](https://d2l.ai)
* [Amazon Sagemaker Python SDK](https://sagemaker.readthedocs.io/en/stable/)
* [Kaggle](http://kaggle.com)
* [Papers with code - trends](https://paperswithcode.com/)
* Introduction to Data Science - University of Washington.
* [Jeff Heaton - Applications of Deep Neural Networks.](https://github.com/jeffheaton/t81_558_deep_learning)
* [Medium articles on generative AI, ML analytics...](https://www.medium.com)
* [poe.com](https://poe.com) to search content using LLMs.
* [Made with ML from Goku Mohandas.](https://madewithml.com/)
* [Vision Transformer github from lucidrains](https://github.com/lucidrains/)
