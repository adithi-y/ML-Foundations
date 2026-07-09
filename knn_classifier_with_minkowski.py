import numpy as np

def onehotencode(column):
    unique_labels, reverse_indices = np.unique(column, return_inverse=True)
    onehot = np.zeros((len(column), len(unique_labels)))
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

fruitcolumn = dataarray[:, -1]
onehotencodedfruits, uniquefruits = onehotencode(fruitcolumn)

dataarray = np.array([row[:-1] for row in data], dtype=float)
dataarray = np.hstack((dataarray, onehotencodedfruits))


featurematrix = dataarray[:, :3].astype(float)
targetmatrix = dataarray[:, 3:]


def minkowskidist(arr1, arr2, p):
    sum = 0
    for i in range(len(arr1)):
        sq = (arr1[i]-arr2[i])**p
        sum+= sq
    return (sum)**(1/p)




class knn:
    def __init__(self, k=3, p=3):
        self.k = k
        self.p = p


    def fit(self, xtrain, ytrain):
        # so here i gotta make arrays for the features and the labels so i can input into the euclidean distance function
        self.rows = [np.array(row) for row in xtrain]
        self.labels = np.array(ytrain)


    def predictone(self, x):
        distlist = []
        for row in self.rows:
            distlist.append(minkowskidist(x,row, self.p))

        labeldistpairs = list(zip(distlist,self.labels))
        sortedpairs = sorted(labeldistpairs, key=lambda pair: pair[0])

        smallestklabels = [pair[1] for pair in sortedpairs[:(self.k)]]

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
    

    def predict(self, xtest):
        predictions = []
        for row in xtest:
            predictions.append(self.predictone(row))
        return predictions


knn_classifier = knn(k=3, p=3)
knn_classifier.fit(featurematrix.tolist(), fruitcolumn.tolist())


test_samples = [ [118, 6.2, 0], [160, 7.3, 1], [185, 7.7, 2]]
predictions = knn_classifier.predict(test_samples)
print("Predictions:", [str(label) for label in predictions])