import numpy as np

# function for one-hot encoding a given column
def onehotencode(column):
    # make an array to store the unique labels and an array to store the original array as indices of the unique labels array
    unique_labels, reverse_indices = np.unique(column, return_inverse=True)
    
    # create a zero array with the same number of rows as the column and the 
    onehot = np.zeros((len(column), len(unique_labels)))
    
    # corresponding to the indices of each label, set 1
    onehot[np.arange(len(column)), reverse_indices] = 1
    
    return onehot, unique_labels

data = [
    [150, 7.0, 1, 'Apple'],
    [120, 6.5, 0, 'Banana'],
    [180, 7.5, 2, 'Orange'],
    [155, 7.2, 1, 'Apple'],
    [110, 6.0, 0, 'Banana'],
    [190, 7.8, 2, 'Orange'],
    [145, 7.1, 1, 'Apple'],
    [115, 6.3, 0, 'Banana']
]

dataarray = np.array(data)

# extract the last column and perform one hot encoding
fruitcolumn = dataarray[:, -1]
onehotencodedfruits, uniquefruits = onehotencode(fruitcolumn)

# remove the last column and make all the features of float type
dataarray = np.array([row[:-1] for row in data], dtype=float)

# append the one hot encoded fruit column
dataarray = np.hstack((dataarray, onehotencodedfruits))

# make the feature matrix(3 features) and the target matrix(3 columns because of one hot encoding)
featurematrix = dataarray[:, :3].astype(float)
targetmatrix = dataarray[:, 3:]

# define a function to compute euclidian distance  between two points of n dimensions
def eucdist(arr1, arr2):
    sum = 0
    for i in range(len(arr1)):
        sq = (arr1[i]-arr2[i])**2
        sum+= sq
    return np.sqrt(sum)

# defining a class knn containing the hyper parameter k
class knn:
    def __init__(self, k=3):
        # initialisiing k
        self.k = k

    # defining a method fit to fit to the training data
    def fit(self, xtrain, ytrain):
        # storing training feature and labels for later
        self.rows = [np.array(row) for row in xtrain]
        self.labels = np.array(ytrain)

    # defining a function predictone to predict for a given data point
    def predictone(self, x):
        # initialising and populating list of distances
        distlist = []
        for row in self.rows:
            distlist.append(eucdist(x,row))

        # pairing distances with labels in ascending order of distances
        labeldistpairs = list(zip(distlist,self.labels))
        sortedpairs = sorted(labeldistpairs, key=lambda pair: pair[0])

        # get the smallest k distances and labels
        smallestklabels = [pair[1] for pair in sortedpairs[:(self.k)]]

        # count the number of occurences in each label and take the most common one
        # (basically voting of each of the k nearest neighbours)
        labelcounts = {}
        for label in smallestklabels:
            if label in labelcounts:
                labelcounts[label] += 1
            else:
                labelcounts[label] = 1

        most_common_label = None
        max_count = 0

        for label, count in labelcounts.items():
            if count > max_count:
                most_common_label = label
                max_count = count
        return most_common_label
    
    # using the predictone function predict for the entire testing set
    def predict(self, xtest):
        predictions = []
        for row in xtest:
            predictions.append(self.predictone(row))
        return predictions

# assign the classifier and fit to the training data
knn_classifier = knn(k=3)
knn_classifier.fit(featurematrix.tolist(), fruitcolumn.tolist())

# give test samples and predict 
# and convert predictions to string
test_samples = [ [118, 6.2, 0], [160, 7.3, 1], [185, 7.7, 2]]
predictions = knn_classifier.predict(test_samples)
print("Predictions:", [str(label) for label in predictions])