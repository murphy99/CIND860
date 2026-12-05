# NOTE: superseded by BERT_colab.ipynb (run on Google Colab).
# transformers >=5 dropped TensorFlow/Flax support entirely (no TF* model
# classes exist any more) and requires torch>=2.6 for its PyTorch classes;
# PyTorch stopped publishing macOS Intel (x86_64) wheels after 2.2.2, so
# neither backend is usable in this project's local cind860 environment on
# this machine. See BERT_colab.ipynb for the working, PyTorch+Colab version.

# Install
#pip install transformers tensorflow

# Run
from transformers import TFDistilBertForSequenceClassification, AutoTokenizer
import tensorflow as tf

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = TFDistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# Prepare data
train_encodings = tokenizer(
    X_train_text[:20000],
    truncation=True,
    padding=True,
    max_length=512,
    return_tensors='tf'
)

test_encodings = tokenizer(
    X_test_text[:5000],
    truncation=True,
    padding=True,
    max_length=512,
    return_tensors='tf'
)

# Train
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(
    train_encodings['input_ids'],
    y_train[:20000],
    epochs=3,
    batch_size=16,
    validation_split=0.2
)

# Evaluate
test_loss, test_acc = model.evaluate(test_encodings['input_ids'], y_test[:5000])
print(f"BERT Accuracy: {test_acc:.4f}")