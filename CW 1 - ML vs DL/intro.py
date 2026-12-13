
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# - loading iris dataset
# - feature column names : sepal_length, sepal_width, petal_length, petal_width
# - target column name : species 
iris = load_iris()
X = iris.data
y = iris.target

Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size = 0.2, random_state = 42)

# - applying machine learning decision tree
tree = DecisionTreeClassifier()
tree.fit(Xtrain, ytrain)

prediction = tree.predict(Xtest)
result = accuracy_score(ytest, prediction)
print(f"The Accuracy Score from Machine Learning is {result}")
print('-'*100+'\n')

# - applying deep learning
encoder = OneHotEncoder()
# - reshape (-1,1) means change 1D labels into a 2D column
# - fit_transform : learns the pattern (fit), and then converts them (transform)
ytrain_encoder = encoder.fit_transform(ytrain.reshape(-1,1))
ytest_encoder = encoder.fit_transform(ytest.reshape(-1,1))
print(f"Before One Hot Encoder (Train Data) : {ytrain[:5]}")
print(f"After One Hot Encoder (Train Data) : {ytrain_encoder[:5]}")

# - building deep learning neural network
sequential_model = Sequential([
    # --- 1st layer : input, 2nd layer : hidden layer, last layer : output layer
    # - 16 = output unit/neurons, relu is 1st function applied on "neurons", (4,) : , makes it a tuple
    Dense(16, activation = "relu", input_shape = (4,)), # - first layer
    Dense(16, activation = "relu"), # - second layer
    Dense(3, activation = "softmax") # - last layer
])

# - compile the model
sequential_model.compile(optimizer = "adam", loss = "categorical_crossentropy", metrics = ["accuracy"])

# - training the deep learning model
sequential_model.fit(Xtrain, ytrain_encoder, epochs = 50, batch_size = 5, validation_split = 0.1, verbose = 1)
# - epochs is the # of times it should complete a training
# - batch_size is # many times to process before making weighted changes
# - validation_split is the percent of training data used for validating
# - verbose is to display the training process

# - evaluating the deep learning model
model_loss, model_accuracy = sequential_model.evaluate(Xtest, ytest_encoder, verbose = 1)
print(model_loss)
print(model_accuracy)

