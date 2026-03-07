from pprint import pprint
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight  import compute_class_weight
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import transformers as T


# Set the Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# 1.1 Preparing the instruction data
"""
    From raw data into a trained model begins with the first step of 'preprocessing'. This is were clean, refine and structure the dataset
    to ensure the dispatcher learns from clear and meaningful sights. 
"""
# Load the dataset and remove any rows with missing values to ensure data quality
data_path = "./data/databricks-dolly_augmented.csv"
df = pd.read_csv(data_path).dropna().reset_index(drop=True)

# Get a list of the unique category names from the 'category' column.
unique_categories = df['category'].unique()

# Print the list of unique categories to see the initial state
print("Initial categories in the dataset:\n")
pprint(unique_categories)

# Check the first 10 data to ensure that data have been loaded successfully
print(df.head(10))



"""
In a real-world project, we need to make strategic decisions about the target classes. The raw dataset has several granular categories.
To create a more focused and effective dispatcher, consolidate similar categories. This common practice simplifies the classification task
and can lead to a more robust model.
    
"""

# Create a mapping dictionary to define how categories should be merged
# Keys are the old category names, and values are the new, consolidated names.
category_map={
    "general_qa":"q_and_a",
    "open_qa":"q_and_a",
    "closed_qa":"q_and_a",
    "information_extraction": "information_distillation",
    "summarization": "information_distillation"
}

# Use the replace() method on the 'category' column to apply the mapping
df['category'] = df['category'].replace(category_map)



"""
With final categories defined, it's time to translate them into a format the model cal understand. Convert the text categories into numeric
'labels'. Also will create a reverse mapping dictionary, a tool that will allow to convert the model's numerical output back into human-readable
predictions later on.
"""

# Get an array of the unique, consolidate category names.
unique_categories = df['category'].unique()

# Create a dictionary to map each category name to a unique integer ID.
cate2id = {category: i for i, category in enumerate(unique_categories)}

# Create the new 'label' column in the DataFrame by applying the mapping.
# The .map() function efficiently converts each category name to its corresponding integer ID.
df['label'] = df['category'].map(cate2id)

# Create the reverse mapping from integer ID back to the category name.
id2cat = {id: category for category, id in cate2id.items()}



"""
To finalize this stage of the data pipeline, you'll extract the core components, the 'instruction' texts and their corresponding numerical
'labels', into dedicated lists, ready for the next phase.
"""
# Extract the 'instruction' and 'label' columns into lists
texts = df['instruction'].tolist()
labels = df['label'].tolist()

"""
Perform a final check. A quick look at the class distribution should confirm that the preprocessing steps were successful and show the
final number of samples for each category
"""
print(f"Total samples for classification: {len(texts)}")
print("Class distribution:")

# Iterate through the category-to-ID mapping to report on each class.
for category, label_id in cate2id.items():
    count = labels.count(label_id)
    print(f"  - label{label_id}: {category:<25} {count} samples")


# Set the number of random samples to display, and random_state
num_samples = 10
random_state = 25

# Display a sample of instruction and label pairs.
print(df[['instruction','label']].sample(num_samples,random_state=random_state).to_string(index=False))


## 2- Setting Up the Foundation: DistillBERT
model_name = "distilbert-base-uncased"
model_path = "./distilbert-local-base"

# Check and download DistilBERT model
try:
    print("Trying to load local model....")
    tokenizer = T.AutoTokenizer.from_pretrained(model_path)
    #model = T.AutoModel.from_pretrained(model_path)
    model = T.AutoModelForSequenceClassification.from_pretrained(model_path)
    print("Loaded from local storage.")
except:
    print("Local model not found. Downloading...")
    tokenizer = T.AutoTokenizer.from_pretrained(model_name)
    #model = T.AutoModel.from_pretrained(model_name)
    model = T.AutoModelForSequenceClassification.from_pretrained(model_name)

    tokenizer.save_pretrained(model_path)
    model.save_pretrained(model_path)
    print("Downloaded and saved locally")

print("Model ready.")


# Get the number of unique classes from the 'category' column
num_classes = df['category'].nunique()

# Load the pre-trained distilBERT model and its tokenizer from the local path
bert_tokenizer = T.AutoTokenizer.from_pretrained(model_path)
#model = T.AutoModel.from_pretrained(model_path,num_labels=num_classes)
bert_model = T.AutoModelForSequenceClassification.from_pretrained(model_path,num_labels=num_classes)
print("Model output classes:", bert_model.config.num_labels)




## 3 Assembling the Data Feed for Training

"""
The heart of the data pipeline will be a custom InstructionDataset. This is not going to be just a simple data container,
but an intelligent component that will perform on-the-fly tokenizer.

Everytime the training loop will request a sample, the Dataset will grab the raw text, instantly tokenize it with DistilBERT tokenizer,
and pair it with its correct label. This "just-in-time" processing is an efficient and standard practice in modern NLP pipelines.
"""

class InstructionDataset(Dataset):
    """
    This is the core component, which will serve as the blueprint for preparing each individual sample for the model.

    Custom PyTorch Dataset for text classification.

    This Dataset class stores raw texts and their corresponding labels. It is
    designed to work efficiently with a Hugging Face tokenizer, performing
    tokenization on the fly for each sample when it is requested.

    Args:
        texts (list[str]): A list of raw text strings.
        labels (list[int]): A list of integer labels corresponding to the texts.
        tokenizer: A Hugging Face tokenizer instance used for processing text.

    """

    def __init__(self,texts,labels,tokenizer):
        # Store the list of raw text strings
        self.texts = texts
        # Store the list of integer labels
        self.labels = labels
        # Store the tokenizer instance that will process the text
        self.tokenizer = tokenizer

    def __len__(self):
        " Returns the total number of samples in the dataset. "
        return len(self.texts)

    def __getitem__(self, idx):
        """
        Retrieves and preprocess one sample from the dataset.

        For a given index, this method fetches the corresponding text and label,
        tokenizes the text, and returns a dictionary of tensors.

        Args:
            idx (int): The index of the sample to retrieve.

        Returns:
            dict: A dictionary containing the tokenized inputs ('input_ids',
                  'attention_mask') and the 'labels' as tensors.
        """
        # Get the raw text and label for the specified index
        text = self.texts[idx]
        label = self.labels[idx]

        # Tokenize the text. This single call handles cleaning, tokenization,
        # conversion to numerical IDs, and truncation.
        encoding = self.tokenizer(text,truncation=True,max_length=512)

        # Add the label to the encoding dictionary and convert it to a tensor
        encoding['labels'] = torch.tensor(label,dtype=torch.long)

        return encoding


## 3.2 Splitting Data for Training and Validation
#full_dataset = InstructionDataset(texts,labels,bert_tokenizer)

## Split the dataset to 80% training and 20% validation
#train_dataset, val_dataset = train_test_split(full_dataset,test_size=0.2,random_state=42,shuffle=True)

train_texts, val_texts, train_labels, val_labels = train_test_split(texts,labels,test_size=0.2,random_state=42,shuffle=True,stratify=labels)

train_dataset = InstructionDataset(train_texts,train_labels,bert_tokenizer)
val_dataset = InstructionDataset(val_texts,val_labels,bert_tokenizer)



# Print the number of samples in each set to verify the split
print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")


## 3.3 Defining the Data Collator

"""
Before create batches: the tokens should be in same length. To train the model efficiently, each batch of data must be a uniform tensor.
To handle this, need a component that can dynamically pad the shorter sequences so that every instruction in the batch matches the length
of longest one. This will ensure perfectly shaped, rectangular tensors are always fed to dispatcher. 
"""
def create_data_collator(tokenizer):
    """
    Initializes and returns a data collator for dynamic padding.

    Args:
        tokenizer: A Hugging Face tokenizer instance.

    Returns:
        collator: A transformers.DataCollatorWithPadding instance.:
    """

    # Initialize the data collator
    collator = T.DataCollatorWithPadding(tokenizer=tokenizer)

    return collator

# Create a few tokenized samples with different lengths to simulate a batch
sample_1 = bert_tokenizer("AI is cooked")
sample_1['labels'] = torch.tensor(0)
sample_2 = bert_tokenizer("AI is cooked, so Job Market also cooked")
sample_2['labels'] = torch.tensor(1)
manual_batch = [sample_1, sample_2]

# Initialize the data collator
verify_function = create_data_collator(bert_tokenizer)

# Print the original, un-padded 'input_ids' for each sample
print("--- Before collator (Original input_ids")
for i, sample in enumerate(manual_batch):
    print(f"Sample {i+1} 'input_ids' : {sample['input_ids']}")

print("\n--- After Collator (Padded and batched")
# Pass the list of samples to the collator and inspect the result
collated_batch = verify_function(manual_batch)

# Directly print the final tensor
print(collated_batch['input_ids'])

## Create the official data_collator instance.
data_collator = create_data_collator(bert_tokenizer)





## 3.4 Constructing the Data Loaders
"""
So far data have been refined (Dataset) and the padding mechanism(DataCollator). Now you need to bring them together with DataLoaders.

These powerful iterators are the workhorses that will serve up perfectly collated and shuffled batches to the mode, completing the
automated bridge between the raw data and dispatcher's training loop.

"""



def create_dataloaders(train_dataset, val_dataset, batch_size, collate_fn):
    """
        Creates and returns DataLoader instances for training and validation sets.

        Args:
            train_dataset (Dataset): The training dataset.
            val_dataset (Dataset): The validation dataset.
            batch_size (int): The number of samples per batch.
            collate_fn (callable): The function to merge a list of samples to form a mini-batch.

        Returns:
            tuple: A tuple containing the training DataLoader and validation DataLoader.
        """
    # Create the DataLoader for the training set
    training_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate_fn,shuffle=True)
    # Create the DataLoader for validation set
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_fn,shuffle=False)

    return training_loader, val_loader

# Create the DataLoaders
batch_size = 16
verify_function = create_dataloaders(train_dataset, val_dataset, batch_size, data_collator)

# Inspecting the Train Loader
first_train_batch = next(iter(verify_function[0]))
print("Shape of each tensor in the train batch:")
for key, value in first_train_batch.items():
    print(f"  - {key}: {value.shape}")

print()

# Inspecting the Validation Loader
first_val_batch = next(iter(verify_function[1]))
print("Shape of each tensor in the validation batch:")
for key, value in first_val_batch.items():
    print(f"  - {key}: {value.shape}")




## Lets create train_loader and val_loader with properly shaped batches.
batch_size = 32
train_loader, val_loader = create_dataloaders(train_dataset, val_dataset, batch_size, data_collator)


#### 4 Optimizing the Fine-Tuning Process.
"""
With a robust data pipeline in place, lets focus to the training process itself. Simply feeding data to a model isn't enough.
Professional-grade models are trained with smart, efficient strategies.

There are two powerful techniques to elevate the fine-tuning process: 'weighted loss' to handle class imbalance and 'partial freezing'
for faster, more efficient training. 
"""

## 4.1 Addressing Class Imbalance
"""
A common challenge in real-world dataset is 'class imbalance.' some categories naturally
have more data than others if ignored, the model could become biased, favoring the most common
instructions types and performing poorly on rare ones.

To build a fair and reliable dispatcher, the imbalance must be addressed. Create function to calculate
the 'class weights' which will strategically adjust the loss function. This tells the model
to pay extra attention on the under-represented categories, ensuring it learns to clasify
all instruction types with equal skill.
"""
def calculate_class_weights(train_dataset, device):
    """
       Calculates class weights for handling imbalanced datasets.

       Args:
           train_dataset (torch.utils.data.Subset):
               The training dataset, expected to be a subset object containing
               indices to the original dataset.
           device (torch.device):
               The device (e.g., 'cuda' or 'cpu') to place the final tensor on.

       Returns:
           torch.Tensor: A 1D tensor of class weights.
       """
    # Extract all labels from the training set to calculate class weight
    #train_labels_list = [train_dataset.dataset.labels[i] for i in train_dataset.indices]
    train_labels_list = train_dataset.labels


    # Calculate the class weight by using scikit-learn's utilities
    class_weights = compute_class_weight(class_weight='balanced',classes=np.unique(train_labels_list),y=train_labels_list)

    # Convert the NumPy array of weights into PyTorch tensor of type float
    class_weights_tensor = torch.tensor(class_weights,dtype=torch.float,device=device)

    return class_weights_tensor


# Calculate the class weights for the training set
verify_function = calculate_class_weights(train_dataset, device=DEVICE)

# Display the weights alongside their corresponding category
print("Breakdown of weights per category:")

# Sort the categories by their ID to ensure the order matches the weights tensor
sorted_categories = sorted(cate2id.items(), key=lambda item: item[1])

for category, label_id in sorted_categories:
    # .item() extracts the scalar value from the tensor
    weight = verify_function[label_id].item()
    print(f"  - {category:<25}: {weight:.4f}")



## 4.2 Configuring the loss function
"""
By passing these weights directly to 'nn.CrossEntropyLoss', ensure that every time the model makes a mistake on a rare category,
the penalty is higher. This is the mechanism that forces the dispatcher to become a more balanced and equitable classifier.
"""

# Calculate the class weights for the training set
class_weights = calculate_class_weights(train_dataset, device=DEVICE)

# Initialize the CrossEntropyLoss function with the calculated 'class_weights'
loss_function = nn.CrossEntropyLoss(weight=class_weights)

## 4.3 Implementing an Efficient Fine-Tuning Strategy

"""
Fine-tuning a language model with millions of parameters is computationally expensive and time-consuming. A more pragmatic
and often equally effective approach is partial fine-tuning ( also known as " Parameter-efficient fine-tuning (PEFT))".

The core idea is simple but powerful: Freeze the vast majority of the model's pre-trained layers, which is already have a 
strong understanding of language, and only train the last few layers and the final classification head. This dramatically reduces
 the number of trainable parameters, leading to significantly faster training cycles without a major sacrifice in performance. It's
 a key strategy for developing models quickly and cost-effectively.
"""

#### 5 Partially freeze
"""
Steps are:
1 - Freeze All parameters
    1- First, loop through all the parameters in the model.
    2- Inside the loop "freeze" 'requires_grad' attribute of each parameter.
2 - Unfreeze the last N Transformer Layers:
    1 - The code to unfreeze the final classification head.
    2 - Loop from i in the range of layers to train.
    3 - Inside the loop, select the correct layer from "transformer_layers" using negative indexing. Since the last N layers,
    an index like [-(i +1)] will work (eg., for i =0, it gets the last layer, for i = 1, the second to last layer).
    4 - Once the layers unfreezed, create another loop to iterate through its specific parameters and "unfreeze" their requires_grade attribute.
"""

def  partially_freeze_bert_layers(model, layers_to_train=3):
    """
        Freezes all but the last N transformer layers and the classification head
        of a DistilBERT model. The model is modified in-place.

        Args:
            model (transformers.DistilBertForSequenceClassification):
                The DistilBERT model to modify.

            layers_to_train (int):
                The number of final transformer layers to unfreeze for training.

        Returns:
            transformers.DistilBertForSequenceClassification:
                The same model instance, now modified with the specified layers
                unfrozen.
        """

    # Freeze all the model's parameters
    for param in model.parameters():
        # Freeze the parameter
        param.requires_grad = False

    # Get reference to the list of transformer layers in the model
    transformer_layers = model.distilbert.transformer.layer

    # Loop through the ' Layers to train' times to unfreeze the specified number of final layers.
    for i in range(layers_to_train):
        # Use negative indexing to select layers from the end of the list.
        layer_to_unfreeze = transformer_layers[-(i + 1)]

        # Iterate through all parameters "within the selected layer"
        for param in layer_to_unfreeze.parameters():
            # Unfreeze the parameter.
            param.requires_grad = True


    # Unfreeze the final classification head
    for param in model.pre_classifier.parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model


# Create a partially frozen model instance
verify_function = partially_freeze_bert_layers(bert_model)

# Iterate through the model's parameters to check their status
for name, param in verify_function.named_parameters():
    # Check a parameter from an early, frozen layer
    if 'layer.0.attention.q_lin.weight' in name:
        print(f"Parameter from an EARLY layer: '{name}'")
        print(f"  - Trainable (requires_grad): {param.requires_grad}")

    # Check a parameter from a later, unfrozen layer
    if 'layer.4.attention.q_lin.weight' in name:
        print(f"\nParameter from a LATE layer: '{name}'")
        print(f"  - Trainable (requires_grad): {param.requires_grad}")

    # Check a parameter from the final classification head
    if 'classifier.weight' in name:
        print(f"\nParameter from the CLASSIFIER head: '{name}'")
        print(f"  - Trainable (requires_grad): {param.requires_grad}")



## 5 Training the Dispatcher
"""
So far we build a robust data pipeline and prepared the model by implementing various optimizations. Now, lets orchestrate the training
process, taking all the components meticulously built and using them to teach AI Powered Request Dispatcher how to classify the user intent.
"""

## Configure the training Run
"""
Before running the training loop, lets set key hyperparameters that guide the process, specifically the number of layers to train, the optimizer's
learning rate, and the toatl number of train epochs. 


Lets set:

1 - "Layers_to_train": This control how many of the model's final transformer layers are unfrozen, balancing deeper adaptation against longer
training times.
    NOTE: DistilBERT has a total of 6 transformer layers.
2 - "learning_rate": This sets the optimizer's step size, trading off faster training speed against the risk of overshooting the best solution.
3 - num_epochs: This determines the number of full passes over the training data, balancing more thorough learning against the risk of overfitting.


"""
# Set the number of final transformer layers to unfreeze for training.
layer_to_train = 1
# Set the learning rate for the optimizer
learning_rate = 0.00001
# Set the total number of training epochs
num_epochs = 15


"""
with the configuration validated, call the partially_freeze_bert_layers function. It creates the partial_finetune_model, a model instance
with the specific layers unfrozen, which is now full prepared for the training loop.

Since the dataset is imbalanced, the target is to reach a validation loss below 0.7 and a validation F1 score of 0.8 or more.
"""

partial_finetune_model = partially_freeze_bert_layers(bert_model,layers_to_train=layer_to_train)

##############################################################
#                       Training Loop                        #
##############################################################

# Define Training Loop Function
def training_loop(model,train_loader,val_loader,loss_function,learning_rate,num_epochs,device):
    # Move the model to device
    model.to(device)

    # Optimizer
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),lr=learning_rate)

    for epoch in range(num_epochs):
        #########################
        #      Training         #
        #########################
        model.train()
        total_train_loss  = 0

        for batch in train_loader:
            input_id = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()

            outputs = model(input_id,attention_mask=attention_mask)

            logits = outputs.logits

            loss = loss_function(logits,labels)

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item()
        avg_train_loss = total_train_loss / len(train_loader)

        ##############################
        #       Validation           #
        ##############################

        model.eval()

        total_val_loss = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                outputs = model(input_ids,attention_mask=attention_mask)
                logits = outputs.logits
                loss = loss_function(logits,labels)
                total_val_loss += loss.item()

                preds = torch.argmax(logits, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
            avg_val_loss = total_val_loss / len(val_loader)

            val_accuracy = accuracy_score(all_labels, all_preds)
            val_f1 = f1_score(all_labels, all_preds,average="weighted")
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print(f"Train Loss: {avg_train_loss:.4f}")
            print(f"Val Loss:   {avg_val_loss:.4f}")
            print(f"Val Acc:    {val_accuracy:.4f}")
            print(f"Val F1:     {val_f1:.4f}")

            # Save final results
    results = {
        "val_loss": avg_val_loss,
        "val_accuracy": val_accuracy,
        "val_f1": val_f1
    }
    return model, results






trained_fine_tuned_bert, partial_results = training_loop(
    model=partial_finetune_model,
    train_loader=train_loader,
    val_loader=val_loader,
    loss_function=loss_function,
    learning_rate=learning_rate,
    num_epochs=num_epochs,
    device=DEVICE
)

# Display the results
print("Final Validation Metrics")
print(f"\nLoss:       {partial_results['val_loss']:.4f}")
print(f"Accuracy:   {partial_results['val_accuracy']:.4f}")
print(f"F1:         {partial_results['val_f1']:.4f}\n")




## Testing the Dispatcher on Unseen Instructions
test_data = {
"q_and_a": [
        {"instruction": "Explain the main stages of the water cycle.", "expected": "q_and_a"},
        {"instruction": "What is the historical significance of the Magna Carta?", "expected": "q_and_a"}
    ],
    "classification": [
        {"instruction": "Is this movie review positive or negative? 'The plot was amazing and the acting was superb!'", "expected": "classification"},
        {"instruction": "Is a tomato a fruit or a vegetable?", "expected": "classification"}
    ],
    "information_distillation": [
        {"instruction": "Summarize the main arguments of the article on climate change from this text.", "expected": "information_distillation"},
        {"instruction": "Pull out all the dates mentioned in the following project timeline.", "expected": "information_distillation"}
    ],
    "brainstorming": [
        {"instruction": "Come up with some catchy slogans for a new brand of eco-friendly sneakers.", "expected": "brainstorming"},
        {"instruction": "Suggest some team-building activities for a company retreat.", "expected": "brainstorming"}
    ],
    "creative_writing": [
        {"instruction": "Write a short story about a robot who discovers music.", "expected": "creative_writing"},
        {"instruction": "Compose a haiku about a rainy day.", "expected": "creative_writing"}
    ]
}


def predict_category(model,tokenizer,text,device,id2cat,max_length=128):

    # Put the model in evaluation mode
    model.eval()

    # Tokenize the input text
    encoding = tokenizer(text,return_tensors="pt",padding=True,truncation=True,max_length=max_length)

    # Move tensors to DEVICE
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    # Disable Gradient computation
    with torch.no_grad():

        outputs = model(input_ids,attention_mask=attention_mask)

        logits = outputs.logits

        # Get predicted class id
        predicted_ids = torch.argmax(logits, dim=-1).item()

    # Convert id  to category lable
    predicted_category = id2cat[predicted_ids]

    return predicted_category





### Testing
print("------------- Testing Dispatcher on New data------------------")

# Loop through each category and its list of examples in the dictionary
for category, examples in test_data.items():
    print(f" -- Category: {category} -----")
    for example in examples:
        instruction = example["instruction"]
        expected = example["expected"]


        # Get the model's prediction for the instruction.
        prediction = predict_category(trained_fine_tuned_bert,tokenizer,instruction,DEVICE,id2cat)

        # Check if the predicted was correct and set the result string
        if prediction == expected:
            result = "Correct!"
        else:
            result = "Incorrect!"

        # Print the results in the desired format.
        print(f"Instruction: '{instruction}'")
        print(f"Expected:    {expected}")
        print(f"Predicted:   {prediction}")
        print(f"Result:      {result}\n")





































