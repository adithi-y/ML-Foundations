import numpy as np

# first you define a class called node and give it the following attributes
# value: which is the value that node outputs after performing the computation
# children: the children that node creates
# operation: the operation that node performs
# operation constant: any constant arguments for the operation if needed

class node:
    def __init__(self, value, children=[], op=None, opconst=None):
        self.value = np.array(value)
        self.children = children
        self.op = op
        self.opconst = opconst
        self.grad = None

# now you define two functions for outputting reader friendly values rather than hexadecimal representations of the outputs

    # def __repr__(self):
    #     return node(value={self.value}, op={self.op})

    # def __str__(self):
    #     return self.__repr__()
    def __repr__(self):
        return f"node(value={self.value}, op={self.op})"

    def __str__(self):
        return self.__repr__()
    
# after this you define functions for adding subtracting multiplying dividing and exponentiating any two nodes
# you name the functions with the underscores so python knows to call these functions when encountering a symbol like +,-,*,/,**
# in each of these functions you take a case of performing it for two nodes and the case of performing it for a node and a constant

    def __add__(self, other):
        if isinstance(other,node):
            return node(self.value+other.value, [self, other], "add", None)
        else:
            return node(self.value+other, [self], "add", other)
        
    def __sub__(self, other):
        if isinstance(other, node):
            return node(self.value-other.value, [self, other], "sub", None)
        else:
            return node(self.value-other, [self], "sub", other)
        
    def __mul__(self, other):
        if isinstance(other, node):
            return node(self.value*other.value, [self, other], "mul", None)
        else:
            return node(self.value*other, [self], "mul", other)
        
    def __truediv__(self, other):
        if isinstance(other, node):
            return node(self.value/other.value, [self, other], "div", None)
        else:
            return node(self.value/other, [self], "div", other)
        
    def __pow__(self, other):
        if isinstance(other, node):
            return node(self.value**other.value, [self, other], "pow", None)
        else:
            return node(self.value**other, [self], "pow", other)
        

# then you define reverse functions in case you have computations like 2-node or 5/node

    def __radd__(self, other):
        return node(self.value+other, [self], "add", other)
        
    def __rsub__(self, other):
        return node(self.value-other, [self], "sub", other)
        
    def __rmul__(self, other):
        return node(self.value*other, [self], "mul", other)
        
    def __rtruediv__(self, other):
        return node(self.value/other, [self], "div", other)
        
    def __rpow__(self, other):
        return node(self.value**other, [self], "pow", other)
    
    def backward(self, gradict = None):
        #not sure how to start at root node
        #set root node grad = 1
        if gradict is None:
            gradict = {}

        if not self.children:
            gradict[id(self)] = self.grad.copy()
            return gradict
        
        if self.grad is None:
            self.grad = np.ones_like(self.value)

        for child in self.children:
            if child.grad is None:
                child.grad = np.zeros_like(child.value)
            
            if self.op == 'add':
                child.grad += self.grad

            elif self.op == 'sub':
                if child is self.children[0]:
                    child.grad+= self.grad
                else:
                    child.grad-= self.grad

            elif self.op == 'mul':
                if len(self.children) == 2:
                    if child is self.children[0]:
                        child.grad += self.children[1].value*self.grad
                    else:
                        child.grad += self.children[0].value*self.grad
                else:
                    const = self.opconst if self.opconst is not None else 1
                    child.grad += const*self.grad
            
            elif self.op == 'div':
                if len(self.children) == 2:
                    if child is self.children[0]:
                        child.grad += self.grad*(1/self.children[1].value)
                    else:
                        child.grad -= self.grad*(self.children[0].value/(self.children[1].value*self.children[1].value))
                else:
                    if np.allclose(child.value, self.value * self.opconst):
                        child.grad -= self.grad*self.opconst/self.children[1]**2
                    else:
                        child.grad += self.grad*(1/self.opconst)
                
            elif self.op == 'pow':
                if len(self.children) == 2:
                    a,b = self.children
                    if child is a:
                        child.grad += b*(a**(b-1))
                    else:
                        child.grad += (a**b)*np.log(a)

            child.backward(gradict)

        gradict[id(self)] = self.grad.copy()
        return gradict
    
a = node(np.array([1,5,10]))
b = node(np.array([2,4,6]))
c = node(np.array([1,3,5]))
d = node(np.array([7,8,9]))
e = node(np.array([10,10,10]))

# then you assign the value of the computation a*b+c to another node d

f = 4/((a+b)*c/d)+e

# and finally you print the value of d(an array), the children of d(and all their attributes), and the operation of d

print("Forward pass:")
print("f.value       =", f.value)

grad_dict = f.backward()
print("\nGradients:")
print("a.grad:", grad_dict[id(a)])
print("b.grad:", grad_dict[id(b)])
print("c.grad:", grad_dict[id(c)])
print("d.grad:", grad_dict[id(d)])
print("e.grad:", grad_dict[id(e)])