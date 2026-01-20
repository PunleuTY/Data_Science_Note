![[Pasted image 20260101151217.png]]
- Building a ML model, involving data collection and preparation, selecting an appropriate algorithm, train on the prepared data evaluating its performace through testing and iterating
- Bad data is often called ==_garbage in_==, ==_garbage out_==, and therefore an ML model is only as good as the data used to train it.
![[Pasted image 20260101215712.png]]

There are serveral different type of data to train the ML model, which start first with understanding 
- ==Labeled data== is the dataset where each instance or example is done by a label or target variable that represents the desired output or classification.
	- These labeles typically provided by human experts or obtained through the reliable process
	-  Example: In an image classification task, labeled data would consist of images along with their corresponding class labels (for example, _cat_, _dog_, _car_).

- ==Unlabeled data==  is the dataset where each instance or example is not associated with labels or target variables, the data consist only input feature, without any corresponding output or classification. 
	- Example: A collection of images without any labels or annotations.

Main type of data that is used to train ML model are
- **Structure data**: refers to data that is organized and formatted in a predefined manner, typically in the form of tables or databases with rows and columns
	- This type is suitable for tranditional ML algorithms that require well-defined features or labels
	- **Tabular data:** This includes data stored in spreadsheets, databases, or CSV files, with rows representing instances and columns representing features or attributes.
	- **Time-series data:** This type of data consists of sequences of values measured at successive points in time, such as stock prices, sensor readings, or weather data.
- **Unstructured data**: refers to data that lack of predefined structure or format such as text, images, audio, and video. 
	- This type requires more advanced ML techniques to extract meaningful pattern and insights. 
	- **Text data:** This includes documents, articles, social media posts, and other textual data.
	- **Image data:** This includes digital images, photographs, and video frames.
The ML learning process is traditionally divided into three broad categories: _supervised learning_, _unsupervised_ _learning_, and _reinforcement learning_.
- In _supervised learning_, the algorithms are trained on labeled data.
	- The goal is to learn a mapping function that can predict the output for new, unseen input data.
- _Unsupervised learning_ refers to algorithms that learn from unlabeled data.
	-  The goal is to discover inherent patterns, structures, or relationships within the input data.
- In _reinforcement learning_, the machine is given only a performance score as guidance and semi-supervised learning, where only a portion of training data is labeled.
	- Feedback is provided in the form of rewards or penalties for its actions, and the machine learns from this feedback to improve its decision-making over time.

==Inferencing==
-> Once the model has bee trained, it's time for model to process the information that model has learned to make prediction and decisions which is called ***Inferencing***

There are 2 main types of inferencing in machine learning:
- **Batch inferencing**: when the computer takes a large amount of data, such as images or text, and analyzes it all at once to provide a set of results.
	- This type of inferencing is often used for tasks like data analysis, where the speed of the decision-making process is not as crucial as the accuracy of the results.
- **Real-time inferencing**:  when the computer has to make decisions quickly, in response to new information as it comes in.
	- This is important for applications where immediate decision-making is critical, such as in chatbots or self-driving cars. The computer has to process the incoming data and make a decision almost instantaneously, without taking the time to analyze a large dataset.

Deep Learning Fundamental

- The field of deep learning is inspired by the structure and function of the brain. 
- It involves the use of artificial neural networks, which are computational models that are designed to mimic the way the human brain processes information.

Neural networks
- At the core of deep learning are neural networks. Just like our brains have neurons that are connected to each other, neural networks have lots of tiny units called ==nodes== that are connected together.
- These nodes are organized into layers. The layers include an input layer, one or more hidden layers, and an output layer.


Computer Vision
- Computer vision is a field of artificial intelligence that makes it possible for computers to interpret and understand digital images and videos.
- Deep learning has revolutionized computer vision by providing powerful techniques for tasks such as image classification, object detection, and image segmentation.

NLP - Natural Language Processing
- Natural language processing (NLP) is a branch of artificial intelligence that deals with the interaction between computers and human languages.
- Deep learning has made significant strides in NLP, making possible tasks such as text classification, sentiment analysis, machine translation, and language generation.

Generative AI fundamentals

![[Screenshot 2026-01-02 at 12.40.53 in the afternoon.png]]

# ==Fundamental Models==
Gen AI is powered by models that are pre-trained on internet-scale data and these models are Fundeamental Models (FMs)
- With FMs, instead of gathering labeled data for each model and training multiple models as in traditional ML, you can adapt a single FM to perform multiple tasks. These tasks include text generation, text summarization, information extraction, image generation, chatbot interactions, and question answering
- FMs can also serve as the starting point for developing more specialized models.

The FM lifecycle is a comprehensive process that involves several stages, each playing a crucial role in developing and deploying effective and reliable foundation models.

*Step 1: Data selection* 
- Unlabeled data can be used at scale for pre-training because it is much easier to obtain compared to labeled data. Unlabeled data includes raw data, such as images, text files, or videos, with no meaningful informative labels to provide context. 
- FMs require training on massive datasets from diverse sources.

*Step 2: Pre-training*
- Although traditional ML models rely on supervised, unsupervised, or reinforcement learning patterns, FMs are typically pre-trained through self-supervised learning. With self-supervised learning, labeled examples are not required. Self-supervised learning makes use of the structure within the data to autogenerate labels.
- During the initial pre-training stage, the FM's algorithm can learn the meaning, context, and relationship of the words in the datasets.
	- For example, the model might learn whether drink means beverage, the noun, or swallowing the liquid, the verb.
- After the initial pre-training, the model can be further pre-trained on additional data.This is known as continuous pre-training. The goal is to expand the model's knowledge base and improve its ability to understand and generalize across different domains or tasks.

*Step 3: Optimization* 
- Pre-trained language models can be optimized through techniques like **prompt engineering**, **retrieval-augmented generation (RAG)**, and **fine-tuning on task-specific data**. These methods will vary in complexity and cost and will be discussed later in this lesson.

*Step 4: Evaluation* 
Whether or not you fine-tune a model or use a pre-trained model off the shelf, the next logical step is to evaluate the model.
- An FM's performance can be measured using appropriate metrics and benchmarks. 
- Evaluation of model performance and its ability to meet business needs is important.

*Step 5: Deployment*
- When the FM meets the desired performance criteria, it can be deployed in the target production environment.
- Deployment can involve integrating the model into applications, APIs, or other software systems.

Step 6: Feedback and continuous improvement
- After deployment, the model's performance is continuously monitored, and feedback is collected from users, domain experts, or other stakeholders.
- This feedback, along with model monitoring data, is used to identify areas for improvement, detect potential biases or drift, and inform future iterations of the model. 
- The feedback loop permits continuous enhancement of the foundation model through fine-tuning, continuous pre-training, or re-training, as needed.

There are a few types of FMs that are essential to understanding genertive AI's capabilities 

==Large Language models LLMs==

**Large language models (LLMs)** can be based on a variety of architectures, but the most common architecture in today's state-of-the-art models is the transformer architecture. 
- Transformer-based LLMs are powerful models that can understand and generate human-like text. 
- They are trained on vast amounts of text data from the internet, books, and other sources, and learn patterns and relationships between words and phrases.

To better understand how LLMs work, choose the following tabs to learn about tokens and embeddings and vectors.
- **Tokens** are the basic units of text that the model processes. 
	- Tokens can be words, phrases, or individual characters like a period. 
	- Tokens also provide standardization of input data, which makes it easier for the model to process.
	- Example : As an example, the sentence "A puppy is to dog as a kitten is to cat." might be broken up into the following tokens: “A” “puppy” “is” “to” “dog” “as” "a" “kitten” “is” “to” "cat."
![[Pasted image 20260102134531.png]]
- Embeddings and Vectors : 
	- **Embeddings** are numerical representations of tokens, where each token is assigned a vector (a list of numbers) that captures its meaning and relationships with other tokens.
	- These **vectors** are learned during the training process and allow the model to understand the context and nuances of language.
	- For example, the embedding vector for the token "cat" might be close to the vectors for "feline" and "kitten" in the embedding space, indicating that they are semantically related. This way, the model can understand that "cat" is similar to "feline" and "kitten" without being explicitly programmed with those relationships.
![[Screenshot 2026-01-02 at 1.48.08 in the afternoon.png]]
-> ***Final thoughts of LLMs***
- LLMs use these tokens, embeddings, and vectors to understand and generate text. 
- The models can capture complex relationships in language, so they can generate coherent and contextually appropriate text, answer questions, summarize information, and even engage in creative writing.

==Diffusion models==
Diffusion is a deep learning architecture system that starts with pure noise or random data.
- The models gradually add more and more meaningful information to this noise until they end up with a clear and coherent output, like an image or a piece of text.
- Diffusion models learn through a <u>two-step process</u> of ***forward diffusion*** and ***reverse diffusion***.

==Forward diffusion== 
Using forward diffusion,  the system gradually introduces a small amount of noise to an input image until only the noise is left over.
![[Pasted image 20260102140001.png]]
==Reverse diffusion==
In the subsequent reverse diffusion step, the noisy image is gradually introduced to denoising until a new image is generated.
![[Pasted image 20260102140032.png]]
**Although some of the most well-known and impressive applications of diffusion models have been text-to-image models, diffusion models can be applied to a variety of tasks beyond just image generation.**

==Multimodal models==
Instead of just relying on a single type of input or output, like text or images, multimodal models can process and generate multiple modes of data simultaneously. 
- For example, a multimodal model could take in an image and some text as input, and then generate a new image and a caption describing it as output.

These kinds of models learn how different modalities like images and text are connected and can influence each other.

**Multimodal models** can be used for automating video captioning, creating graphics from text instructions, answering questions more intelligently by combining text and visual info, and even translating content while keeping relevant visuals.

==Other generative models==
There are several types of generative models used in ML and AI.
Expand the following tabs to learn more about two of these generative models not yet covered in this lesson.

***Generative adversarial network (GANs)***
GANs are a type of generative model that involves two neural networks competing against each other in a zero-sum game framework. The two networks are generator and discriminator.  
  
**Generator:** This network generates new synthetic data (for example, images, text, or audio) by taking random noise as input and transforming it into data that resembles the training data distribution.  
  
**Discriminator:** This network takes real data from the training set and synthetic data generated by the generator as input. Its goal is to distinguish between the real and generated data.  
  
During training, the generator tries to generate data that can fool the discriminator into thinking it's real, while the discriminator tries to correctly classify the real and generated data. This adversarial process continues until the generator produces data that is indistinguishable from the real data.


Variational autoencoders (VAEs)
VAEs are a type of generative model that combines ideas from autoencoders (a type of neural network) and variational inference (a technique from Bayesian statistics). In a VAE, the model consists of two parts:  
  
**Encoder:** This neural network takes the input data (for example, an image) and maps it to a lower-dimensional latent space, which captures the essential features of the data.  
  
**Decoder:** This neural network takes the latent representation from the encoder and generates a reconstruction of the original input data.  
  
The key aspect of VAEs is that the latent space is encouraged to follow a specific probability distribution (usually a Gaussian distribution), which allows for generating new data by sampling from this latent space and passing the samples through the decoder.


# ==Optimizing model outputs ==
A key part of the foundation model lifecycle is the optimization phase. An FM can be further optimized in several different ways.

These techniques vary in complexity and cost, with the fastest and lowest cost option being prompt engineering.

Prompts act as instructions for foundation models. Prompt engineering focuses on developing, designing, and optimizing prompts to enhance the output of FMs for your needs. It gives you a way to guide the model's behavior to the outcomes that you want to achieve.

A prompt's form depends on the task that you are giving to a model. As you explore prompt engineering examples, you will review prompts containing some or all of the following elements:
- **Instructions**: This is a task for the FM to do. It provides a task description or instruction for how the model should perform.
- **Context**: This is external information to guide the model.
- **Input data**: This is the input for which you want a response.
- **Output indicator**: This is the output type or format.
Example prompt
```
You are an experienced journalist that excels at condensing long articles into concise summaries. Summarize the following text in 2–3 sentences.  
Text: [Long article text goes here]
```

==Fine-tuning==
Although FMs are pre-trained through self-supervised learning and have inherent capability of understanding information, fine-tuning the FM base model can improve performance.
- **Fine-tuning** is a supervised learning process that involves taking a pre-trained model and adding specific, smaller datasets. 
- Adding these narrower datasets modifies the weights of the data to better align with the task.

There are 2 way to fine-tuning a model:
 - **Instruction fine-tuning** uses examples of how the model should respond to a specific instruction. Prompt tuning is a type of instruction fine-tuning.
- **Reinforcement learning from human feedback (RLHF)** provides human feedback data, resulting in a model that is better aligned with human preferences.

**NOTE**: Consider this use case for fine-tuning. If you are working on a task that requires industry knowledge, you can take a pre-trained model and fine-tune the model with industry data. If the task involves medical research, for example, the pre-trained model can be fine-tuned with articles from medical journals to achieve more contextualized results.

==**Retrieval-augmented generation**==
**Retrieval-augmented generation (RAG)** is a technique that supplies domain-relevant data as context to produce responses based 
on that data.
- This technique is similar to fine-tuning. However, rather than having to fine-tune an FM with a small set of labeled examples, RAG retrieves a small set of relevant documents and uses that to provide context to answer the user prompt.
- RAG will not change the weights of the foundation model, whereas fine-tuning will change model weights.