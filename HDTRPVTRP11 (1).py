import numpy as np
from gurobipy import Model, GRB, quicksum
import random
import matplotlib.pyplot as plt
import pandas as pd

# Seed for reproducibility
random.seed(42)
np.random.seed(42)

# Number of customers
num_customers = 50

# Generate unique grid coordinates for customers (aligned on 0, 1.5, 3, ..., 15)
grid_points = np.arange(0, 16, 1.5)
coordinates = set()
while len(coordinates) < num_customers + 2:
    coordinates.add((random.choice(grid_points), random.choice(grid_points)))
coordinates = np.array(list(coordinates))

coordinates[0] = [0, 0]  # Start depot
coordinates[-1] = [0, 0]  # End depot (same as start depot)

# Number of drones
num_drones_type1 = 2
num_drones_type2 = 2
num_drones = num_drones_type1 + num_drones_type2

# Parameters
truck_speed = 28.8  # km/h
truck_service_time = 1 / 60  # hours (1 minute)

drone_speed_type1 = 36  # km/h
drone_battery_life_type1 = 0.5  # hours (30 minutes)
drone_service_time_type1 = 0.5 / 60  # hours (30 seconds)

drone_speed_type2 = 25  # km/h
drone_battery_life_type2 = 0.75  # hours (45 minutes)
drone_service_time_type2 = 0.5 / 60  # hours (30 seconds)

M = 10000  # Large constant for constraints

# Calculate travel times and battery consumptions (each unit represents 1 kilometer)
def manhattan_distance(point1, point2):
    return abs(point1[0] - point2[0]) + abs(point1[1] - point2[1])

def euclidean_distance(point1, point2):
    return np.hypot(point1[0] - point2[0], point1[1] - point2[1])

num_nodes = num_customers + 2
travel_time_truck = np.zeros((num_nodes, num_nodes))
time_required_drone = np.zeros((num_drones, num_nodes, num_nodes))
battery_consumption_drone = np.zeros((num_drones, num_nodes, num_nodes))

for i in range(num_nodes):
    for j in range(num_nodes):
        if i != j:
            distance = manhattan_distance(coordinates[i], coordinates[j])
            travel_time_truck[i][j] = distance / truck_speed + truck_service_time
            for l in range(num_drones):
                if l < num_drones_type1:
                    time_required_drone[l][i][j] = (euclidean_distance(coordinates[i], coordinates[j]) / drone_speed_type1) + drone_service_time_type1
                    battery_consumption_drone[l][i][j] = (euclidean_distance(coordinates[i], coordinates[j]) / drone_speed_type1) / drone_battery_life_type1
                else:
                    time_required_drone[l][i][j] = (euclidean_distance(coordinates[i], coordinates[j]) / drone_speed_type2) + drone_service_time_type2
                    battery_consumption_drone[l][i][j] = (euclidean_distance(coordinates[i], coordinates[j]) / drone_speed_type2) / drone_battery_life_type2

# Create the HDTRP model
model_hdtrp = Model("HDTRP")

# Decision variables for HDTRP
x_hdtrp = model_hdtrp.addVars(num_nodes, num_nodes, vtype=GRB.BINARY, name="x_hdtrp")
h_hdtrp = model_hdtrp.addVars(num_drones, num_nodes, num_nodes, vtype=GRB.BINARY, name="h_hdtrp")
w_hdtrp = model_hdtrp.addVars(num_nodes, vtype=GRB.CONTINUOUS, name="w_hdtrp")
v_hdtrp = model_hdtrp.addVars(num_nodes, vtype=GRB.CONTINUOUS, name="v_hdtrp")

# Objective function for HDTRP: minimize sum of truck travel times and waiting times
model_hdtrp.setObjective(
    quicksum(travel_time_truck[i, j] * x_hdtrp[i, j] for i in range(num_nodes) for j in range(num_nodes)) +
    quicksum(w_hdtrp[i] for i in range(num_nodes)),
    GRB.MINIMIZE
)

# Constraints for HDTRP
model_hdtrp.addConstr(quicksum(x_hdtrp[0, j] for j in range(1, num_customers + 1)) == 1)
model_hdtrp.addConstr(quicksum(x_hdtrp[i, num_customers + 1] for i in range(1, num_customers + 1)) == 1)

model_hdtrp.addConstrs((quicksum(x_hdtrp[i, j] for j in range(num_nodes) if j != i) ==
                        quicksum(x_hdtrp[j, i] for j in range(num_nodes) if j != i)
                        for i in range(1, num_customers + 1)), "FlowBalance")

model_hdtrp.addConstrs((v_hdtrp[i] - v_hdtrp[j] + M * x_hdtrp[i, j] <= M - 1 for i in range(1, num_customers + 1)
                        for j in range(1, num_customers + 1) if i != j), "SubtourElimination")

model_hdtrp.addConstrs((quicksum(x_hdtrp[i, j] for i in range(num_nodes) if i != j) +
                        quicksum(h_hdtrp[l, i, j] for i in range(num_nodes) for l in range(num_drones) if i != j) == 1
                        for j in range(1, num_customers + 1)), "ServiceEachCustomer")

model_hdtrp.addConstrs((M * quicksum(x_hdtrp[i, j] for j in range(num_nodes) if j != i) >=
                        quicksum(h_hdtrp[l, i, j] for j in range(num_nodes) if j != i)
                        for i in range(num_nodes) for l in range(num_drones)), "DroneDispatchFeasibility")

model_hdtrp.addConstrs((quicksum(battery_consumption_drone[l][i][j] * h_hdtrp[l, i, j] for i in range(num_nodes) for j in range(num_nodes) if i != j) <= 1
                        for l in range(num_drones)), "BatteryCapacity")

model_hdtrp.addConstrs((w_hdtrp[i] >= quicksum(time_required_drone[l][i][j] * h_hdtrp[l, i, j] for j in range(num_nodes) if j != i)
                        for i in range(num_nodes) for l in range(num_drones)), "TruckWaitingTime")

model_hdtrp.addConstr(v_hdtrp[0] == 0, "InitialDepot")

# Set a time limit or MIP gap for HDTRP
model_hdtrp.Params.TimeLimit = 10  # Set a time limit of 30 seconds
# model_hdtrp.Params.MIPGap = 0.05  # Set a MIP gap of 5%

# Optimize the HDTRP model
model_hdtrp.optimize()

# Function to map node indices to coordinates
def map_indices_to_coordinates(route, coordinates):
    return [(coordinates[i], coordinates[j]) for (i, j) in route]

# Plot the HDTRP results
def plot_routes(coordinates, truck_route, drone_routes, waiting_times, num_drones_type1, title):
    plt.figure(figsize=(12, 12))
    truck_color = 'red'
    type1_drone_color = 'darkorange'
    type2_drone_color = 'blue'

    # Plot the gridlines
    grid_range = np.arange(0, 16, 1.5)
    for x in grid_range:
        plt.axhline(y=x, color='lightgray', linestyle='--')
        plt.axvline(x=x, color='lightgray', linestyle='--')

    # Plot truck routes
    for (start, end) in truck_route:
        plt.plot([start[0], end[0]], [start[1], start[1]], marker='o', color=truck_color)
        plt.plot([end[0], end[0]], [start[1], end[1]], marker='o', color=truck_color)
        plt.text(start[0], start[1], str(start), fontsize=12)
        plt.text(end[0], end[1], str(end), fontsize=12)

    # Plot drone routes
    for l, route in enumerate(drone_routes):
        if l < num_drones_type1:
            color = type1_drone_color
        else:
            color = type2_drone_color
        for (start, end) in route:
            plt.plot([start[0], end[0]], [start[1], end[1]], marker='x', linestyle='dotted', color=color)
            plt.text(start[0], start[1], str(start), fontsize=12)
            plt.text(end[0], end[1], str(end), fontsize=12)

    plt.scatter(coordinates[:, 0], coordinates[:, 1], c='red')
    plt.scatter(coordinates[0, 0], coordinates[0, 1], c='green', marker='s')  # Start depot
    plt.scatter(coordinates[-1, 0], coordinates[-1, 1], c='blue', marker='s')  # End depot
    plt.title(title)
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.xticks(grid_range)
    plt.yticks(grid_range)
    plt.show()

# Plot the HDTRP routes
if model_hdtrp.status == GRB.OPTIMAL or model_hdtrp.status == GRB.TIME_LIMIT:
    truck_route_hdtrp = [(i, j) for i in range(num_nodes) for j in range(num_nodes) if x_hdtrp[i, j].X > 0.5]
    drone_routes_hdtrp = [[(i, j) for i in range(num_nodes) for j in range(num_nodes) if h_hdtrp[l, i, j].X > 0.5] for l in range(num_drones)]
    truck_route_formatted_hdtrp = map_indices_to_coordinates(truck_route_hdtrp, coordinates)
    drone_routes_formatted_hdtrp = [map_indices_to_coordinates([(i, j) for i in range(num_nodes) for j in range(num_nodes) if h_hdtrp[l, i, j].X > 0.5], coordinates) for l in range(num_drones)]
    plot_routes(coordinates, truck_route_formatted_hdtrp, drone_routes_formatted_hdtrp, {}, num_drones_type1, "Truck and Drone Routes (HDTRP)")

# Create the VRP model
model_vrp = Model("VRP")

# Decision variables for VRP
x_vrp = model_vrp.addVars(num_nodes, num_nodes, vtype=GRB.BINARY, name="x_vrp")
v_vrp = model_vrp.addVars(num_nodes, vtype=GRB.CONTINUOUS, name="v_vrp")

# Objective function for VRP: minimize sum of truck travel times
model_vrp.setObjective(
    quicksum(travel_time_truck[i, j] * x_vrp[i, j] for i in range(num_nodes) for j in range(num_nodes)),
    GRB.MINIMIZE
)

# Constraints for VRP
model_vrp.addConstr(quicksum(x_vrp[0, j] for j in range(1, num_customers + 1)) == 1)
model_vrp.addConstr(quicksum(x_vrp[i, num_customers + 1] for i in range(1, num_customers + 1)) == 1)

model_vrp.addConstrs((quicksum(x_vrp[i, j] for j in range(num_nodes) if j != i) ==
                      quicksum(x_vrp[j, i] for j in range(num_nodes) if j != i)
                      for i in range(1, num_customers + 1)), "FlowBalance")

model_vrp.addConstrs((v_vrp[i] - v_vrp[j] + M * x_vrp[i, j] <= M - 1 for i in range(1, num_customers + 1)
                      for j in range(1, num_customers + 1) if i != j), "SubtourElimination")

model_vrp.addConstr(v_vrp[0] == 0, "InitialDepot")

# Ensure each customer is visited exactly once
model_vrp.addConstrs((quicksum(x_vrp[i, j] for i in range(num_nodes) if i != j) == 1
                      for j in range(1, num_customers + 1)), "VisitEachCustomer")

# Set a time limit or MIP gap for VRP
model_vrp.Params.TimeLimit = 300  # Set a time limit of 30 seconds

# Optimize the VRP model
model_vrp.optimize()

# Plot the VRP routes
if model_vrp.status == GRB.OPTIMAL or model_vrp.status == GRB.TIME_LIMIT:
    truck_route_vrp = [(i, j) for i in range(num_nodes) for j in range(num_nodes) if x_vrp[i, j].X > 0.5]
    truck_route_formatted_vrp = map_indices_to_coordinates(truck_route_vrp, coordinates)
    plot_routes(coordinates, truck_route_formatted_vrp, [], {}, 0, "Truck Routes (VRP)")

# Function to calculate total distance
def calculate_total_distance(route, distance_matrix):
    total_distance = 0
    for (i, j) in route:
        total_distance += distance_matrix[i][j]
    return total_distance

# Print VRP distances
if model_vrp.status == GRB.OPTIMAL or model_vrp.status == GRB.TIME_LIMIT:
    truck_distance_vrp = calculate_total_distance(truck_route_vrp, travel_time_truck)
    print(f"VRP Truck total distance: {truck_distance_vrp} km")
    print("VRP Truck route:", map_indices_to_coordinates(truck_route_vrp, coordinates))

# Print HDTRP distances
if model_hdtrp.status == GRB.OPTIMAL or model_hdtrp.status == GRB.TIME_LIMIT:
    truck_route_hdtrp = [(i, j) for i in range(num_nodes) for j in range(num_nodes) if x_hdtrp[i, j].X > 0.5]
    drone_routes_hdtrp = [[(i, j) for i in range(num_nodes) for j in range(num_nodes) if h_hdtrp[l, i, j].X > 0.5] for l in range(num_drones)]

    # Calculate distances for HDTRP
    truck_distance_hdtrp = calculate_total_distance(truck_route_hdtrp, travel_time_truck)
    drone_distances_hdtrp = [calculate_total_distance(route, time_required_drone[l]) for l, route in enumerate(drone_routes_hdtrp)]

    # Print distances for HDTRP
    print(f"HDTRP Truck total distance: {truck_distance_hdtrp} km")
    for l, distance in enumerate(drone_distances_hdtrp):
        print(f"HDTRP Drone {l + 1} total distance: {distance} km")

    # Print the routes for HDTRP
    print("HDTRP Truck route:", map_indices_to_coordinates(truck_route_hdtrp, coordinates))
    for l, route in enumerate(drone_routes_hdtrp):
        drone_route = [(i, j) for (i, j) in route]
        print(f"HDTRP Drone {l + 1} route:", map_indices_to_coordinates(drone_route, coordinates))
