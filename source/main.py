from timeit import main

import numpy as np
import scipy as sp
from scipy.optimize import minimize
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
import splines
import matplotlib.pyplot as plt
from intersect import intersection
from helper import plot_spline_2d
import random
from numpy import pi as PI
import time
import secrets
import sys

start = time.perf_counter() # starting with a Timestamp to measure the time it takes to run the code

'''Defining global variables'''
MAX_RADIUS= 7               # Maximum absolute distance one point on the track can be away from the previous point on the track
MIN_RADIUS = 2              # Minimum absolute distance from one point on the track to the previous one
MAX_ANGLE = 3*PI/4          # Maximum angle between the ingoing vector to one point and the outgoing vector from that point
MAX_KNOTS = 20              # Number of points defining the track
MAX_DEVIATION = 10          # Twice the maximum deviation of random points in x and y direction, it gets centered around 0
TRACK_HEIGHT = 3            # Height of the simulated track above the ground anchors
MAX_CONNECTOR_LENGTH = 5    # Maximum allowed length for connections between ground anchors and points on the track
EVALUATE_INTERVALS = 100    # Number of intervals used to approximate intersections between the spline and the connection-circle
NUM_ANCHORS = np.array([7,6,5,4,3,2,1])             # Number of anchors to be used (will get removed later)
FITNESS_EPSILON = 1e-2      # Arbitrary Epsilon-factor to shift intersections to recognize distances inside anchors and remove those from
                            # fitness consideration
INFINITY = 1e99

DEBUGGING_EVALUATE = False          # Boolean to turn on/off printing of debugging information for the evaluate-function
F_VAR = 0.4
MAX_GEN = 400
TARGET = 10
SHOW_IMPROV =True
CR = 0.7
MAX_AGENTS = 30

rng = np.random.default_rng(42)        # Zufallszahlengenerator
circle_radius = np.sqrt(MAX_CONNECTOR_LENGTH**2 - TRACK_HEIGHT**2)
global i
i = 0
'''Defining functions'''

def shape_creator(points_number):
    # Ein eingangiger Parameter t, 2 Ausgänge x(t) und y(t)
    t = np.linspace(0, 2*np.pi, points_number)
    # x = [(2+np.sin(5*t))*np.cos(t), (2+np.sin(5*t))*np.sin(t)]
    # x = t*[np.cos(t), np.sin(t)]
    x = [10*np.sin(t) ,5 * np.cos(t)]
    x_1 = x[0].reshape(-1, 1)
    x_2 = x[1].reshape(-1, 1)
    p = np.hstack((x_1, x_2))
    p= p[:-1]
    print("p: ", p)

    return p

def point_changer(p_original,level):
    p_neu = np.empty((0, 2))
    print("p_original: ", p_original)
    print("level: ", level)
    print("len ", range(len(p_original)))
    if(level == 1):
        for i in range(len(p_original)):
            rand_sighn = secrets.randbits(1)
            print("rand_sighn: ", rand_sighn)
            if rand_sighn == 0:
                p_neu = np.append(p_neu, [(p_original[i][0], p_original[i][1]+(secrets.randbits(3))*1.5)], axis=0)
            else:
                p_neu = np.append(p_neu, [(p_original[i][0], p_original[i][1]-(secrets.randbits(3))*1.5)], axis=0)
    elif(level == 2):
        print("entering level 2")
        for i in range(len(p_original)):
            # input("Press Enter to continue...")
            rand_sighn = secrets.randbits(2)
            # print("rand_sighn: ", rand_sighn)
            # print("p_neu: ", p_neu)
            if rand_sighn == 0:
                p_neu = np.append(p_neu, [(p_original[i][0]+(secrets.randbits(3))*1.5, p_original[i][1]+(secrets.randbits(3))*1.5)], axis=0)   
            elif rand_sighn == 1:
                p_neu = np.append(p_neu, [(p_original[i][0]-(secrets.randbits(3))*1.5, p_original[i][1]+(secrets.randbits(3))*1.5)], axis=0)
            elif rand_sighn == 2:
                p_neu = np.append(p_neu, [(p_original[i][0]-(secrets.randbits(3))*1.5, p_original[i][1]-(secrets.randbits(3))*1.5)], axis=0)
            else:
                p_neu = np.append(p_neu, [(p_original[i][0]+(secrets.randbits(3))*1.5, p_original[i][1]-(secrets.randbits(3))*1.5)], axis=0)
            
    print("p_neu: ", p_neu)
    return p_neu,p_original

# def reorder_points(track):
#     ordered_track = np.empty((0, 2))
#     for i in np.arange(0, len(track),2):
#         ordered_track = np.append(ordered_track, [(track[i], track[i+1])], axis=0)
#         print("ordered_track: ", ordered_track)
#     print("ordered_track: ", ordered_track)
#     input("Press Enter to continue after ordering track...")
#     return ordered_track

def get_random_track(debug_info = True, max_radius = MAX_RADIUS, min_radius = MIN_RADIUS, max_angle = MAX_ANGLE, max_knots = MAX_KNOTS, max_deviation = MAX_DEVIATION):
    vertices = np.array([[0,0]])

    while len(vertices) < max_knots:
        current_point = vertices[-1:]
        if(debug_info): print(current_point)
        dx = max_deviation*random.random()- max_deviation/2 #Generate random x and y deviaten to add onto the current point, centered on 0
        dy = max_deviation*random.random()- max_deviation/2
        deviation = np.array([dx,dy])
        random_point = current_point + deviation
        if(debug_info): print(random_point)
        if(len(vertices) == 1): # If there is only one point so far, the next one is automatically valid
            vertices = np.append(vertices, random_point,axis=0)
            if(debug_info): print('First point is always valid')
            continue
        previous_point = vertices[-2]
        if(debug_info): print(previous_point)
        previous_segment =current_point-previous_point
        if(debug_info): print(previous_segment)

        next_segment = random_point - current_point
        if(debug_info): print(next_segment)

        next_len = np.linalg.vector_norm(next_segment)
        if(debug_info): print(next_len)
        segments_dotproduct = np.dot(previous_segment[0], next_segment[0])
        segments_lenproduct = np.linalg.vector_norm(previous_segment)*np.linalg.vector_norm(next_segment)
        theta = np.arccos(segments_dotproduct/segments_lenproduct)
        if (min_radius <= next_len <= max_radius):
            if(debug_info): print(next_len)
            if(debug_info): print("Vector length ok")
        else:
            if(debug_info): print(next_len)
            if(debug_info): print("Vector either too short or too long")
            continue
        if (np.absolute(theta) < max_angle):
            if(debug_info): print(theta)
            if(debug_info): print("Angle ok")
        else:
            if(debug_info): print(theta)
            if(debug_info): print("Angle too big")
            continue
        vertices = np.append(vertices, random_point, axis=0)
    if(debug_info): print(vertices)
    return vertices

def get_random_point_on_track(track, debug_info = True, number_knots = MAX_KNOTS):
    random_progress = number_knots*random.random()
    if(debug_info): print(random_progress)
    random_point = track.evaluate(random_progress)
    if(debug_info): print(random_point)
    return random_point

def get_random_segment(number_knots = MAX_KNOTS):
    random_segment = (number_knots-1)*random.random()
    return random_segment

def get_distance_interpolator(spline, num_intervals = EVALUATE_INTERVALS):
    time_values = np.array([])
    distance_values = np.array([])
    cumulative_distance = 0

    
    for time0, time1 in zip(spline.grid[:-1], spline.grid[1:]):
        intermediate_times = np.linspace(time0, time1, num_intervals+1)

        velocity_vectors = spline.evaluate(intermediate_times, 1)
        velocities = np.linalg.norm(velocity_vectors, axis=1)

        intermediate_distances = cumulative_trapezoid(
            velocities,
            intermediate_times,
            initial=0
        )
        if len(time_values)>0:
            intermediate_times = intermediate_times[1:]
            intermediate_distances = intermediate_distances[1:]
        time_values = np.append(time_values, intermediate_times)
        distance_values = np.append(distance_values, intermediate_distances + cumulative_distance)
        cumulative_distance += intermediate_distances[-1]

    time_to_distance = PchipInterpolator(time_values, distance_values)

    return time_to_distance 

def get_fitness(intersections, interpolator, spline, anchor_points, fitness_epsilon = FITNESS_EPSILON):
    s_points = np.array(interpolator(intersections))
    last_point = interpolator(spline.grid[-1])
    distances = np.array([])
    for i,s_point in enumerate(s_points[1:]):
        if s_point == s_points[-1]:
            remaining_distance = last_point - s_point
            lap_distance = remaining_distance + s_points[0]
            shifted_time = intersections[i+1] + remaining_distance*fitness_epsilon
            shifted_point = spline.evaluate(shifted_time)
            inside_anchor = False
            for anchor_point in anchor_points:
                dist = np.linalg.norm(anchor_point - shifted_point)
                if(dist < circle_radius):
                    inside_anchor = True
                    break
            if (not inside_anchor):
                distances = np.append(distances, lap_distance)
        
        distance_along_spline = s_point - s_points[i]
        shifted_time = intersections[i] + distance_along_spline*fitness_epsilon
        shifted_point = spline.evaluate(shifted_time)
        inside_anchor = False
        for anchor_point in anchor_points:
            dist = np.linalg.norm(anchor_point - shifted_point)
            if(dist < circle_radius):
                inside_anchor = True
                break
        if(not inside_anchor):
            distances = np.append(distances, distance_along_spline)

    if(distances.size == 0):
        fitness = INFINITY
        print("Zero distances found, please investigate\n")
    else:
        fitness = distances[np.argmax(distances)]
    return fitness

def segment_polynomials(spline):
    """Pro Segment: Koeffizienten (4,2), höchste Potenz zuerst, lokaler Parameter u in [0,1]."""
    g = np.asarray(spline.grid, dtype=float)
    u = np.linspace(0, 1, 4)
    V = np.vander(u, 4)                      # Spalten: u^3, u^2, u, 1
    polys = []
    for a, b in zip(g[:-1], g[1:]):
        pts = np.asarray(spline.evaluate(a + u * (b - a)))   # (4, 2)
        polys.append(np.linalg.solve(V, pts))                # (4, 2)
    return g, polys

def segment_boxes(polys):
    """Achsenparallele Box pro Segment über die Bézier-Kontrollpunkte (garantiert umschließend)."""
    boxes = []
    for A, B, C, D in polys:                 # p(u) = A u^3 + B u^2 + C u + D
        P = np.array([D, D + C/3, D + 2*C/3 + B/3, A + B + C + D])
        boxes.append((P.min(axis=0), P.max(axis=0)))
    return boxes

def filter_segments(boxes, center, radius):
    """Indizes der Segmente, deren Box die Quadrat-Hülle des Kreises überlappt."""
    c = np.asarray(center, dtype=float)
    lo, hi = c - radius, c + radius
    return [i for i, (bmin, bmax) in enumerate(boxes)
            if np.all(bmax >= lo) and np.all(bmin <= hi)]

def circle_crossings(g, polys, boxes, center, radius, tol=1e-9):
    """Parameterwerte t (im Original-Parameter des Splines), bei denen die Kurve den Kreis schneidet."""
    c = np.asarray(center, dtype=float)
    times = []
    for i in filter_segments(boxes, c, radius):
        q = polys[i].copy()                  # (4, 2)
        q[3] -= c                            # p(u) - c
        f = np.polymul(q[:, 0], q[:, 0]) + np.polymul(q[:, 1], q[:, 1])
        f[-1] -= radius**2                   # |p-c|^2 - r^2, Grad 6
        for root in np.roots(f):
            if abs(root.imag) < tol and -tol <= root.real <= 1 + tol:
                u = min(max(root.real, 0.0), 1.0)
                times.append(g[i] + u * (g[i+1] - g[i]))
    return np.unique(np.round(times, 9))     # Doppelte an Segmentgrenzen entfernen

def mo_function(spline, g, polys, boxes, anchor_points, circle_radius,plotten=False):
    if plotten:
        fig, ax = plt.subplots()
        ax.grid()
        ax.set_title(f"Track with {len(anchor_points)} anchors")
        ax.axis('equal')
        plot_spline_2d(spline, ax=ax,dots_per_second=30)
    all_crossing_times_mb = np.array([])
    
    for anchor_point in anchor_points:
        
        crossing_times_mb = circle_crossings(g, polys, boxes, anchor_point, circle_radius)
        all_crossing_times_mb = np.append(all_crossing_times_mb, crossing_times_mb)
        crossing_points_mb = spline.evaluate(crossing_times_mb) if len(crossing_times_mb) else []

        if plotten:
            circle = plt.Circle((anchor_point[0],anchor_point[1]),circle_radius,color='g',fill=False)
            ax.plot(anchor_point[0],anchor_point[1],'o', color='y')
            for point in crossing_points_mb:
                #print(point)
                x = point[0]
                y = point[1]
                ax.plot(x, y, 'o', color="r")
            ax.add_patch(circle)
    return all_crossing_times_mb

def create_multiple_agents(anchor_number, s1, g, polys, boxes, circle_radius, distance_interpolator,total_track_length):
    fitnesses = np.array([])
    state_vectors = np.array([])
    track_increments = total_track_length/anchor_number
    while True:
        # Initialize the array of anchor points
        anchor_points = np.array([np.array(s1.evaluate(track_increments))])
        random_anc_points = np.sort(np.random.uniform(s1.grid[0],s1.grid[-1],size=anchor_number))
        anchor_points = np.asarray(s1.evaluate(random_anc_points))
        # print("size Anchor points: ", anchor_points.size)
        all_crossing_times = mo_function(s1, g, polys, boxes,anchor_points, circle_radius)
        all_crossing_times = np.unique(all_crossing_times, sorted=True)
        fitness = get_fitness(all_crossing_times, distance_interpolator, s1, anchor_points)
        state_vector = np.ndarray.flatten(anchor_points)
        state_vector = np.array(anchor_points)
                
        print("Fitness: ", fitness)
        fitnesses = np.append(fitnesses, fitness)  
        state_vectors = np.append(state_vectors, state_vector)  
        if len(fitnesses) >= MAX_AGENTS:
            break
        
    return fitnesses, state_vectors

def crossover_T_vec(agent_v, student_agent):
    CR_r = np.random.random(size=agent_v.size)
    # print("CR_r: ", CR_r)
    agent_T =np.array([])
    for i in np.arange(0,agent_v.size):
        if CR_r[i] < CR:
            agent_T = np.append(agent_T, agent_v[0][i])
        else:
            agent_T = np.append(agent_T, student_agent[i])
    return agent_T

def evaluate_new_agent(anchor_points, s1, g, polys, boxes, circle_radius, distance_interpolator,gen):
    global i
    i += 1
    if (i%10 == 0) and i < 100 and SHOW_IMPROV:
        print(f"Generation {gen}: Evaluating new agent with anchor points: {anchor_points}")
        crossings = np.unique(mo_function(s1, g, polys, boxes, anchor_points, circle_radius,plotten=True))
    elif i== 100 and SHOW_IMPROV:
        crossings = np.unique(mo_function(s1, g, polys, boxes, anchor_points, circle_radius,plotten=True))
        input("Press Enter to continue...")
    else:
        crossings = np.unique(mo_function(s1, g, polys, boxes, anchor_points, circle_radius))
        # input("Press Enter to continue...")
    return get_fitness(crossings, distance_interpolator, s1, anchor_points)

def de_generation(pop, fit, F, CR, rng, lower, upper, s1, g, polys, boxes, circle_radius, distance_interpolator,gen):
    N, n, _ = pop.shape                                 # Anzahl der Agenten, Anzahl der Anker, 2D-Koordinaten
    for i in range(N):
        others = [j for j in range(N) 
                  if j != i
                 ]
        a, b, c = rng.choice(others, size=3, replace=False) # Drei verschiedene Agenten auswählen

        v = pop[a] + F * (pop[b] - pop[c])            # Mutation, Form (n, 2)

        mask = rng.random((n, 2)) < CR                 # Crossover pro Komponente
        mask[rng.integers(n), rng.integers(2)] = True  # mindestens eine aus v
        trial = np.where(mask, v, pop[i])              # Trial-Vektor
        trial = np.clip(trial, lower, upper)           # Grenzen

        f_trial = evaluate_new_agent(trial, s1, g, polys, boxes, circle_radius, distance_interpolator,gen)
        if f_trial <= fit[i]:                          # Selektion
            pop[i] = trial
            fit[i] = f_trial
        
    return pop, fit

def main():
    'All of these only need to run once per spline'
    a = input("choose a methode for generating the spline:\n1: random track\n2: user defined track\n")
    if a == "1":
        track = get_random_track(debug_info=False)
    elif a == "2":
        num_points = int(input("Enter the number of points for the user-defined track: \n"))
        track = shape_creator(num_points)
        print("track:", track)
        track, track_original = point_changer(track, int(input("Enter the level of change for the track (1 or 2): \n")))
    else:
        print("Invalid input")
        exit()

    print("track finished:", track)
    print("shape_track:", track.shape)
    
    s1  = splines.CatmullRom(track, endconditions='closed')

    total_track_length = s1.grid[-1] - s1.grid[0]
    distance_interpolator = get_distance_interpolator(s1)
    g, polys = segment_polynomials(s1)
    boxes = segment_boxes(polys)
    lower = track.min(axis=0) - circle_radius   # Rahmen um die Strecke
    upper = track.max(axis=0) + circle_radius
    'Needs to be recalculated every time the number of anchors is changed (for now constant)'
    start_all_time = time.perf_counter()
    time_mv = np.array([])
    fig, ax = plt.subplots()
    ax.axis('equal')
    ax.grid()
    plot_spline_2d(s1, ax=ax,dots_per_second=30)
    plt.title(f"Track")
    plt.ion()
    plt.show()
    print("Track plotted, now press Enter to continue to the optimization or q to quit")
    a = input("Press Enter to continue...")
    if a == "q":
        plt.close()
        sys.exit()
    best_of_all = np.array([])
    better_target_reached = np.array([])
    for i in np.arange(0,NUM_ANCHORS.size):
    # for i in np.arange(0,2):
        print(f"Processing {NUM_ANCHORS[i]} anchors")
        hit_target = False

        'All of the following code is needed for the actual optimiziation, needs to run for every agent'
        start_mv = time.perf_counter()

        'The anchors wouldn\'t need to be regenerated, they are defined by the agent itself.'
        'First generation should have some amount of randomness, otherwise it\'s a bit pointless.'
        Agents_list_fitnesses, Agent_state_vectors = create_multiple_agents(
            NUM_ANCHORS[i], s1, g, polys, boxes, circle_radius, distance_interpolator, total_track_length)
        Agent_state_vectors = np.reshape(Agent_state_vectors, (-1, NUM_ANCHORS[i], 2))

        pop, fit = Agent_state_vectors, Agents_list_fitnesses

        for gen in range(MAX_GEN):
            
            pop, fit = de_generation(pop, fit, F=F_VAR, CR=CR, rng=rng, lower=lower, upper=upper,s1=s1, g=g, polys=polys, 
                                     boxes=boxes, circle_radius=circle_radius, distance_interpolator=distance_interpolator,gen=gen)
            print(f"Anker {NUM_ANCHORS[i]}, Generation {gen}: beste Fitness {fit.min():.3f}")
            if fit.min() < TARGET:
                hit_target = True
                if gen < 50:
                    print("Target reached in generation ", gen)
                    if fit.min()< (TARGET*3/4):
                        better_target_reached = np.append(better_target_reached, True)
                        print("Target reached in generation ", gen, " with fitness ", fit.min())
                        break
                    else:
                        better_target_reached = np.append(better_target_reached, False)
                        continue
                else:
                    better_target_reached = np.append(better_target_reached, False)
                    break
                
        Agent_state_vectors, Agents_list_fitnesses = pop, fit
        idx_best_fitness = np.argmin(fit)

        print("Optimization completed for ", NUM_ANCHORS[i], " anchors")
        print("Best fitness: ", Agents_list_fitnesses[idx_best_fitness])
        best_of_all = np.append(best_of_all, Agents_list_fitnesses[idx_best_fitness])
        print("The best agent is: ", Agent_state_vectors[idx_best_fitness])
        mo_function(s1, g, polys, boxes, Agent_state_vectors[idx_best_fitness], circle_radius, plotten=True)
        if hit_target:
            print("\n continue to next number of anchors")
            end_mv = time.perf_counter()
            time_mv =np.append(time_mv, end_mv - start_mv)
        else:
            print("\n couldn't optimize below threshold, stopping")
            break

    end_all_time = time.perf_counter()
    print("Total time for all anchors: ", end_all_time - start_all_time,'s')

    for i in np.arange(0,best_of_all.size):
        print(f"{NUM_ANCHORS[i]} anchors best fitness is: ", best_of_all[i])
        if len(better_target_reached) > i:
            print("Better target reached: ", better_target_reached[i])

    print("Best fitness: ", np.min(best_of_all))
    min_idx = np.argmin(best_of_all)
    print("Anchor number with best fitness: ", NUM_ANCHORS[min_idx])
    print("Best fitness: ", np.max(best_of_all))
    max_idx = np.argmax(best_of_all)
    print("Anchor number with worst fitness: ", NUM_ANCHORS[max_idx])
    print("Time for each anchor number: ", time_mv)



if __name__ == "__main__":
    main()
    input("Time to view plots.")