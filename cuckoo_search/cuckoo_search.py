
import numpy as np

# --------------------------------
# STEP 1: Take input from the user
# --------------------------------

print("CUCKOO SEARCH BASED MPPT")
print("------------------------")

Voc = float(input("Enter Open Circuit Voltage (Voc): "))
Isc = float(input("Enter Short Circuit Current (Isc): "))
Vm = float(input("Enter approximate MPP Voltage (Vm): "))
Im = float(input("Enter approximate MPP Current (Im): "))

# Maximum power (used to define the example PV curve)
Pmax = Vm * Im

# --------------------------------
# STEP 2: Solar panel power model
# --------------------------------

def solar_power(V):

    # Simplified power-voltage curve
    sigma = Voc / 4

    P = Pmax * np.exp(
        -((V - Vm) ** 2) / (2 * sigma ** 2)
    )

    return P


# --------------------------------
# STEP 3: Cuckoo Search parameters
# --------------------------------

n = 10             # Number of cuckoos
iterations = 50    # Number of iterations
pa = 0.25          # Discovery probability

# Generate random initial voltages
nests = np.random.uniform(0, Voc, n)

# --------------------------------
# STEP 4: Calculate initial power
# --------------------------------

fitness = np.array([solar_power(v) for v in nests])

# --------------------------------
# STEP 5: Cuckoo Search Algorithm
# --------------------------------

for iteration in range(iterations):

    for i in range(n):

        # Generate a new cuckoo voltage
        step = np.random.normal(0, 1)

        new_voltage = nests[i] + step * (Voc / 10)

        # Keep voltage within limits
        new_voltage = np.clip(new_voltage, 0, Voc)

        # Calculate new power
        new_power = solar_power(new_voltage)

        # Randomly select another nest
        j = np.random.randint(0, n)

        # Replace nest if new power is higher
        if new_power > fitness[j]:

            nests[j] = new_voltage
            fitness[j] = new_power

    # Discover and replace some poor nests
    for i in range(n):

        if np.random.random() < pa:

            nests[i] = np.random.uniform(0, Voc)

            fitness[i] = solar_power(nests[i])

# --------------------------------
# STEP 6: Find Maximum Power Point
# --------------------------------

best_index = np.argmax(fitness)

best_voltage = nests[best_index]
best_power = fitness[best_index]

# Calculate current at MPP
best_current = best_power / best_voltage

# --------------------------------
# STEP 7: Display results
# --------------------------------

print("\n--------- MPPT RESULTS ---------")

print("Maximum Power Voltage :", round(best_voltage, 2), "V")

print("Maximum Power Current :", round(best_current, 2), "A")

print("Maximum Power Output  :", round(best_power, 2), "W")

print("--------------------------------")
