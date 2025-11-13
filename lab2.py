import numpy as np
import time


np.set_printoptions(precision=5, suppress=True)


#-------
#LSQ

def solveLSQ(x_data, y_data, k):
    print(f"\nCALCULATING LSQ FOR ORDER k = {k}")
    A = np.column_stack([x_data**j for j in range (k + 1)])

    # C*a=d
    C = A.T @ A # matrix C
    d = A.T @ y_data # vector d

    print("\nSystem of Normal equations:")
    print("Matrix C:")
    print(C)
    print("Vector d:")
    print(d)

    # solve the system C*a=d for the coefficient vector a
    try:
        a = np.linalg.solve(C, d)

        print("Approximation coefficients:")
        print (a)
        return a
    except np.linalg.LinAlgError:
        print(f"\nERROR: The system is singular for k={k}!")
        return None
    
def evaluatePoly(coeff, x):
    p = 0.0

    for i, a_i in enumerate(coeff):
        p += a_i * (x ** i)
    return p
    
def manualData():
    print("\nDATA ENTERING")

    while True:
        try:
            n = int(input("N of data points: "))
            if n < 1:
                print("ERROR: You must have at least 1 data point!")
            else:
                break
        except ValueError:
            print("INVALID INPUT: enter an integer!")

    x_list = []
    y_list = []

    print(f"\nEnter {n} X and Y pairs:")
    for i in range(n):
        while True:
            try:
                x_val = float(input(f"   Enter X[{i}]: "))
                y_val = float(input(f"   Enter Y[{i}]: "))
                x_list.append(x_val)
                y_list.append(y_val)
                break
            except ValueError:
                print("INVALID INPUT: enter a number!")

    return np.array(x_list), np.array(y_list)

def functionData():
    print("function: y=sin((5x)*exp(x))")
    print("range: x = -2 to 2")
    print("△x: 0.5")

    start = -2
    stop = 2
    step = 0.5

    x_points = np.arange(start, stop + (step * 0.1), step)
    y_points = np.sin(5 * x_points) * np.exp(x_points)

    return x_points, y_points

def main():
    print("\nSelect (1,2):")
    print("1) manual entry (like table)")
    print("2) generate from function y=sin((5x)*exp(x))")

    choice = ""
    while choice not in ("1", "2"):
        choice = input("enter 1 or 2:")

    if choice == "1":
        X_points, Y_points = manualData()
    else:
        X_points, Y_points = functionData()

    N = len(X_points)

    print(f"\nSUCCESS: loaded {N} data points:")
    print("X:", X_points)
    print("Y:", Y_points)

    # to get order k
    while True:
        try:
            k_order = int(input(f"\nEnter the order of the approximation polynomial 'k':"))
            if k_order < 0:
                print("ERROR: order must be non-negative!")
            elif k_order >= N:
                print(f"WARNING: order k={k_order} is >= number of points N={N}. This will result interpolation!")
                break
            else:
                break
        except ValueError:
            print("INVALID INPUT: enter an integer!")

    # solve the LSQ system 
    coeffs = solveLSQ(X_points, Y_points, k_order)

    if coeffs is not None:

        # evaluate the resulting polynomial
        print("\n---POLYNOMIAL EVALUATION---")
        print("The resulting polynomial:")
        poly_str = "P(X) = "

        for i, c in enumerate(coeffs):
            poly_str += f"({c:=.4f})*x^{i} "
        print(poly_str)

        while True:
            try:
                x_val_str = input("\nEnter an 'x' value to evaluate ('q' to quit):")
                if x_val_str.lower() == 'q':
                    print("Exiting evaluation loop...")
                    break

                x_val = float(x_val_str)
                y_val = evaluatePoly(coeffs, x_val)
                print(f"-> P({x_val}) = {y_val:.6f}")

            except ValueError:
                print("INVALID INPUT: enter a number or 'q'!")


#-------
#Cubic Spline

def DefinePoints():
    while True:
        try: 
            NumberOfPoints = int(input("Enter the number of points: "))
            if NumberOfPoints >= 2:
                break
            else:
                print("The number of points must be at least 2!")
        except ValueError:
            print("Invalid input. You have to enter an integer number")

    print("Enter the points (x y):")
    Points = []
    for i in range(NumberOfPoints):
        while True:
            try:
                Point = input("Point" + str(i+1) + ": ").strip().split()
                if len(Point) != 2: 
                    raise ValueError("You have to enter two numbers")
                x, y = map(float, Point)
                Points.append((x,y))
                break
            except ValueError as Error:
                print("Invalid input: ", Error)
    return np.array(Points)


def GetCoefficients(Points):
    p = np.asarray(Points, float)
    p = p[p[:, 0].argsort()] #Sorting by x in ascending order
    x, y = p[:, 0], p[:, 1] #Dividing into 2 arrays x and y 
    n = len(x)
    if n < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("X values must be increasing and unique") 
    
    h = np.diff(x) #Distance between x(k+1) and x(k)

    #Empty containers to calculate M later
    A = np.zeros((n,n))
    B = np.zeros(n)

    #First and last points are zero (natural spline)
    A[0, 0] = A[-1, -1] = 1.0
    for i in range (1, n-1):

        #h(i-1)M(i-1) + 2(h(i-1)+h(i))M(i) + h(i)M(i+1) 
        A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2*(h[i - 1] + h[i]), h[i]

        #6[(y(i+1)-y(i))/h(i) - (y(i)-y(i-1))/h(i-1)]
        B[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])

    M = np.linalg.solve(A, B) # AM = B, second derivatives of all points


    #Each cubic spline is = a[i]+b[i](x-x[i])+c[i](x-x[i])^2+d[i](x-x[i])^3
    a = y[:-1] #a[i] = y(i)
    b = (y[1:] - y[:-1]) / h - (h / 6) * (2 * M[:-1] + M[1:])
    c = 0.5 * M[:-1]
    d = (M[1:] - M[:-1]) / (6 * h)

    return x, a, b, c, d

#Evaluate the spline at given points xq
def EvaluateSpline(x, a, b, c, d, XTest):

    #Making sure XTest is an array
    X = np.atleast_1d(XTest).astype(float)

    if (X < x[0]).any() or (X > x[-1]).any():
        raise ValueError("XTest is outside spline range")
    
    #Finding the right interval for each xq where it can be inserted
    idx = np.searchsorted(x, X, side = 'right') - 1

    #Making sure idx is within bounds 
    idx = np.clip(idx, 0, len(a) - 1)

    #Calculating the local coordinates
    t = X - x[idx]

    #Evaluating the spline polynomial
    Y = a[idx] + b[idx]*t + c[idx]*t**2 + d[idx]*t**3
    return Y if np.ndim(XTest) else Y.item()



#Decimals shows how many digits to round to
def Equations(x, a, b, c, d, decimals = 6):
    #Rounding to "decimals"
    r = lambda v: np.round(v, decimals)
    for i in range (len(a)):
        print("[", r(x[i]), ",", r(x[i+1]), ")]: S(x) = ", 
                r(a[i]), " + ", r(b[i]), "*(x - ", r(x[i]), ") + ",
                r(c[i]), "*(x - ", r(x[i]), ")^2 + ",
                r(d[i]), "*(x - ", r(x[i]), ")^3")
        
#Exporting coefficients to use in Matlab
def ExportCoeffs(x, a, b, c, d, path="SplineCoeffs.csv"):
    xi = x[:-1]
    xr = x[1:]
    coeffs = np.column_stack([xi, xr, a, b, c, d])  
    np.savetxt(path, coeffs, delimiter=",", fmt="%.18e",
               header="xi,xr,a,b,c,d", comments="")
    print("Saved high-precision coefficients to ", path)
        


if __name__ == "__main__":
   
    while True:
        print("1. Least Squares Approximation")
        print("2. Cubic Spline Interpolation")
        print("3. Exit")

        Choice = input("Your choice: ")

        if Choice == '1':
            print("\nSelect (1,2):")
            print("1) manual entry (like table)")
            print("2) generate from function y=sin((5x)*exp(x))")

            ChoiceLSQ = ""
            while ChoiceLSQ not in ("1", "2"):
                ChoiceLSQ = input("enter 1 or 2:")

            if ChoiceLSQ == "1":
                X_points, Y_points = manualData()
            else:
                X_points, Y_points = functionData()

            N = len(X_points)

            print(f"\nSUCCESS: loaded {N} data points:")
            print("X:", X_points)
            print("Y:", Y_points)

            # to get order k
            while True:
                try:
                    k_order = int(input(f"\nEnter the order of the approximation polynomial 'k':"))
                    if k_order < 0:
                        print("ERROR: order must be non-negative!")
                    elif k_order >= N:
                        print(f"WARNING: order k={k_order} is >= number of points N={N}. This will result interpolation!")
                        break
                    else:
                        break
                except ValueError:
                    print("INVALID INPUT: enter an integer!")

            # solve the LSQ system 
            TStart = time.perf_counter()

            coeffs = solveLSQ(X_points, Y_points, k_order)

            TEnd = time.perf_counter()
            print("Computation time: ", (TEnd - TStart)*1e6, " microseconds")

            if coeffs is not None:

                # evaluate the resulting polynomial
                print("\n---POLYNOMIAL EVALUATION---")
                print("The resulting polynomial:")
                poly_str = "P(X) = "

                for i, c in enumerate(coeffs):
                    poly_str += f"({c:=.4f})*x^{i} "
                print(poly_str)

                while True:
                    try:
                        x_val_str = input("\nEnter an 'x' value to evaluate ('q' to quit):")
                        if x_val_str.lower() == 'q':
                            print("Exiting evaluation loop...")
                            break

                        x_val = float(x_val_str)

                        TEvalStart = time.perf_counter()
                        y_val = evaluatePoly(coeffs, x_val)
                        TEvalEnd = time.perf_counter()
                        print("Evaluation time: ", (TEvalEnd - TEvalStart)*1e6, " microseconds")

                        print(f"-> P({x_val}) = {y_val:.6f}")

                    except ValueError:
                        print("INVALID INPUT: enter a number or 'q'!")

        elif Choice == '2':
                while True: 
                    print("Choose the option: ")
                    print("1. Enter points manually")
                    print("2. Use predefined function")
                    print("3. Use predefined data from table 2")
                    print("4. Exit")

                    ChoiceCubic = input("Your choice: ")

                    if ChoiceCubic == '1':
                        print(" ")
                        Points = DefinePoints()

                        TStart = time.perf_counter()
                        x, a, b, c, d = GetCoefficients(Points)
                        TEnd = time.perf_counter()
                        print("Computation time: ", (TEnd - TStart)*1e6, " microseconds")

                        print("Spline equations:")
                        Equations(x, a, b, c, d, 4)

                        try: 
                            TestX = input("Enter one x in range [" + str(x[0]) + ", " + str(x[-1]) + "] to evaluate S(x): ").strip()
                            if TestX: 
                                TestX = float(TestX)

                                TEvalStart = time.perf_counter()
                                Sx = EvaluateSpline(x, a, b, c, d, TestX)
                                TEvalEnd = time.perf_counter()
                                print("Evaluation time: ", (TEvalEnd - TEvalStart)*1e6, " microseconds")

                                print("S(", TestX, ") = ", np.round(Sx, 6))
                        except ValueError as Error:
                            print("Invalid input: ", Error)

                        ExportCoeffs(x, a, b, c, d)

                        print(" ")
        


                    elif ChoiceCubic == '2':
                        print(" ")
                        x = np.round(np.arange(-2.2, 2.3, 0.5), 1)
                        y = np.sin(5*x) * np.exp(x)
                        Points = np.column_stack((x, y))

                        TStart = time.perf_counter()
                        x, a, b, c, d = GetCoefficients(Points)
                        TEnd = time.perf_counter()
                        print("Computation time: ", (TEnd - TStart)*1e6, " microseconds")

                        print("Function: y = sin(5x) * e^x")
                        print("X values: ", x)
                        print("Y values: ", y)
                        print("Spline equations:")
                        Equations(x, a, b, c, d, 4)

                        try: 
                            TestX = input("Enter one x in range [" + str(x[0]) + ", " + str(x[-1]) + "] to evaluate S(x): ").strip()
                            if TestX: 
                                TestX = float(TestX)

                                TEvalStart = time.perf_counter()    
                                Sx = EvaluateSpline(x, a, b, c, d, TestX)
                                TEvalEnd = time.perf_counter()
                                print("Evaluation time: ", (TEvalEnd - TEvalStart)*1e6, " microseconds")

                                print("S(", TestX, ") = ", np.round(Sx, 6))
                        except ValueError as Error:
                            print("Invalid input: ", Error)

                        ExportCoeffs(x, a, b, c, d)
                        print(" ")
            

                    elif ChoiceCubic == '3':
                        print(" ")
                        Points = np.array([
                            [-3.2, 10],
                            [-2.1, -2],
                            [0.4, 0],
                            [0.7, -7],
                            [2.0, 7],
                            [2.5, 0],
                            [2.777, 0]
                        ])
                        TStart = time.perf_counter()
                        x, a, b, c, d = GetCoefficients(Points)
                        TEnd = time.perf_counter()
                        print("Computation time: ", (TEnd - TStart)*1e6, " microseconds")

                        print("Spline equations:")
                        Equations(x, a, b, c, d, 4)

                        try: 
                            TestX = input("Enter one x in range [" + str(x[0]) + ", " + str(x[-1]) + "] to evaluate S(x): ").strip()
                            if TestX: 
                                TestX = float(TestX)

                                TEvalStart = time.perf_counter()
                                Sx = EvaluateSpline(x, a, b, c, d, TestX)
                                TEvalEnd = time.perf_counter()
                                print("Evaluation time: ", (TEvalEnd - TEvalStart)*1e6, " microseconds")
                                
                                print("S(", TestX, ") = ", np.round(Sx, 6))
                        except ValueError as Error:
                            print("Invalid input: ", Error)


                        ExportCoeffs(x, a, b, c, d)
                        print(" ")

                    elif ChoiceCubic == '4':
                        print("Exiting")
                        break

        elif Choice == '3':
            print("Exiting")
            break


  


