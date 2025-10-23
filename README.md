**1.Task 1: Identifying  the Ideology of the Speaker**

I choose to use Hungarian dataset for this project. I observed that the dataset for Task 1 had a significant class imbalance. After loading the data, I checked the label distribution and found:

●	Label 0: 709 samples

●	Label 1: 2226 samples

This imbalance could negatively impact model performance, as the model might become biased towards the dominant class. To address this, I decided to apply oversampling to the minority class (label: 0). Using the resample function from sklearn.utils, I oversampled the minority class to match the majority class, resulting in 2,226 samples for each class.
To avoid order bias, I shuffled the dataset before performing a train-test split. I stratified the split to ensure that the distribution of labels in the training and validation sets remained balanced. This approach felt necessary to ensure the model generalizes well across both classes during evaluation.
As for the model and tokenization part I used bert-base-multilingual-cased as the base model, I also tried the XLM-Roberta base model but decided to move on from bert-base model. . I loaded the tokenizer from Hugging Face’s transformers library and tokenized the data, truncating and padding sequences to a maximum length of 512 tokens.
Since we are expected to use text-en for one task and original text for the other, I choose to use text-en for this task and original text for the other task, so for the task 1, if the text has a missing translation or an incorrect translation I used original text to replace broken translation and move on.

**1.1.Fine Tuning Setup for Task 1**


●	Learning Rate: I experimented with multiple values and found that 1e-5 worked best.

●	Weight Decay: Set to 0.04. Initially, I tried values between 0.01 and 0.1, but 0.04 provided the most stable results.

●	Batch Size: 8 for both training and validation. Larger batch sizes led to memory issues.

●	Epochs: 5. I chose this after testing different values, balancing training time with performance gains.

●	Evaluation Strategy: I evaluated the model at the end of each epoch and saved the best-performing checkpoint.

For loss computation, I used CrossEntropyLoss. I created a custom trainer class to handle this and monitored accuracy, precision, recall, and F1 score during evaluation.

**1.2.Results and Analysis for Task 1**

After fine-tuning, I evaluated the model on the validation set. The results were like this after epoch 5:

●	Accuracy: 0.95

●	F1 Score: 0.95

●	Precision: 0.96

●	Recall: 0.94

●	Validation Loss: 0.23

●	Training Loss: 0.06


I noticed that oversampling significantly improved the recall for the minority class. Without oversampling, the model often misclassified label 0 samples. After balancing the data, the model’s performance improved across all metrics. However, I observed that oversampling can lead to potential overfitting, especially when the same data points are repeated multiple times.


**2.Task 2: Identifying the Power of the Speaker**


I observed that the dataset for Task 1 had a class imbalance, not as much as the first tasks imbalance but still will likely cause trouble. After loading the data, I checked the label distribution and found:

●	Label 0: 1535 samples

●	Label 1: 1062 samples

To solve this issue, I calculated class weights using the compute_class_weight function from sklearn. This helped penalize the majority class during training and allowed the model to focus more on the minority class. At first my approach to solve class imbalance was oversampling the minority class as I did in the first task but trying class weights approach resulted better for me. The data was split into training and validation sets like in the first phase.

**2.1.	Fine Tuning Setup for Task 2**

I used the same bert-base-multilingual-cased model as in Task 1 but with the original Hungarian text (text) rather than the English-translated version (text_en). This allowed me to test the model’s capability to classify non-English text directly.


●	Learning Rate: 2e-5

●	Weight Decay: 0.04, following the same experimentation process as Task 1.

●	Batch Size: 16 for both training and validation. A larger batch size was feasible due to the slightly smaller dataset size, also increasing the batch size helped a lot to improve my overall scores and reducing the validation loss.

●	Epochs: 4. I opted for one less epoch compared to Task 1 to minimize overfitting, which was evident in initial experiments.

●	Evaluation Strategy: The model was evaluated at the end of each epoch, and the best-performing checkpoint was saved.


For the loss function, I modified the standard CrossEntropyLoss by incorporating class weights to balance the contribution of each class during backpropagation. This was integrated into a custom Trainer class to handle weighted loss computation.

**2.2.	Results and Analysis for Task 2**

After fine-tuning, I evaluated the model on the validation set. The results were as follows:

●	Accuracy: 0.85

●	F1 Score: 0.81

●	Precision: 0.82

●	Recall: 0.80

●	Training Loss: 0.31

●	Validation Loss: 0.40

Despite balancing techniques, I observed that the model tended to overfit, as indicated by a higher validation loss relative to training loss. This suggested that while the model performed well on the training data, it struggled to generalize fully to unseen data.

_To overcome with the overfitting problem I experimented with the following:_

●	Increased Dropout: Raising the dropout probability helped reduce overfitting but negatively impacted the convergence rate, leading to lower F1 scores.

●	Layer Freezing: I froze the first four layers initially, gradually reducing to two. However, this significantly lowered performance, indicating that the model needed more flexibility to adapt to the domain-specific nuances of Hungarian parliamentary text.

Ultimately, I retained the class-weighting approach as the most effective balance between performance and overfitting mitigation.

**Comparison To Task-1:**

Task 2’s results showed slightly lower performance compared to Task 1. I believe this discrepancy stems from the use of original (Hungarian) text rather than the English-translated version. The model likely benefited from the higher-quality embeddings in English during Task 1. Nonetheless, the fine-tuned model for Task 2 still demonstrated strong performance, particularly in terms of recall.

**Future Improvements:**

●	Data Augmentation: Augmenting the minority class could help further mitigate overfitting by introducing variability.

●	Domain Adaptation: Training a language-specific BERT model for Hungarian could enhance performance by providing embeddings better suited to the linguistic structure of the text.




**3.Zero-Shot Causal Model Analysis and Comparison**

Causal language models are not inherently designed for classification tasks. When used in a zero-shot setting, the model relies entirely on the prompt to infer the task, making performance more inconsistent. Thats why we got very poor results compared to the BERT model. In contrast, BERT is fine-tuned specifically on the task (classification), learning patterns directly from the data.

The causal language model shows poor performance in identifying opposition speeches. Recall for class 1 is extremely low at 0.09, meaning the model rarely identifies opposition cases correctly. In contrast, recall for class 0 is very high at 0.97, indicating the model overwhelmingly predicts governing party speeches. Precision for class 1 is higher at 0.74 but rarely used, leading to a low F1 score of 0.16. Overall accuracy is 0.53, slightly better than random guessing. The model's bias toward class 0 highlights its struggle with class imbalance and zero-shot classification. 

Overall, the fine-tuned BERT model consistently outperforms the causal language model in accuracy, recall, and precision. The BERT model handles class imbalance more effectively and can identify opposition speeches with greater reliability, while the causal language model tends to favor the governing party class and struggles to detect opposition cases.

When running CLM inference on native language (text), performance drops compared to English (text_en). This is because the CLM may have better pretraining on English corpora, making Hungarian text harder to classify. BERT models are multilingual and fine-tuned directly on Hungarian data providing better results for native text.


