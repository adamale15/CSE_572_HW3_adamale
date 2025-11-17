"""
Ashish Anand Damale (1233464065)
"""

import numpy as np
import pandas as pd
import time
from collections import Counter


class KMeans:    
    def __init__(self, k, metric='euclidean', max_iter=500, random_state=42):
        self.k = k
        self.metric = metric
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None
        self.iterations = 0
        self.time_taken = 0
        self.converged_reason = None
        
    def _euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2, axis=1))
    
    def _cosine_distance(self, x1, x2):
        norm1 = np.linalg.norm(x1, axis=1, keepdims=True)
        norm2 = np.linalg.norm(x2, axis=1, keepdims=True)
        norm1[norm1 == 0] = 1
        norm2[norm2 == 0] = 1
        x1_normalized = x1 / norm1
        x2_normalized = x2 / norm2
        cosine_sim = np.sum(x1_normalized * x2_normalized, axis=1)
        cosine_sim = np.clip(cosine_sim, -1, 1)
        return 1 - cosine_sim
    
    def _jaccard_distance(self, x1, x2):
        minimum = np.minimum(x1, x2)
        maximum = np.maximum(x1, x2)
        sum_min = np.sum(minimum, axis=1)
        sum_max = np.sum(maximum, axis=1)
        sum_max[sum_max == 0] = 1
        jaccard_sim = sum_min / sum_max
        return 1 - jaccard_sim
    
    def _calculate_distance(self, X, centroids):
        distances = np.zeros((X.shape[0], self.k))
        for i, centroid in enumerate(centroids):
            centroid_matrix = np.tile(centroid, (X.shape[0], 1))
            if self.metric == 'euclidean':
                distances[:, i] = self._euclidean_distance(X, centroid_matrix)
            elif self.metric == 'cosine':
                distances[:, i] = self._cosine_distance(X, centroid_matrix)
            elif self.metric == 'jaccard':
                distances[:, i] = self._jaccard_distance(X, centroid_matrix)
        return distances
    
    def _calculate_sse(self, X, labels, centroids):
        sse = 0
        for i in range(self.k):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                if self.metric == 'euclidean':
                    sse += np.sum((cluster_points - centroids[i]) ** 2)
                elif self.metric == 'cosine':
                    distances = self._cosine_distance(
                        cluster_points, 
                        np.tile(centroids[i], (len(cluster_points), 1))
                    )
                    sse += np.sum(distances ** 2)
                elif self.metric == 'jaccard':
                    distances = self._jaccard_distance(
                        cluster_points, 
                        np.tile(centroids[i], (len(cluster_points), 1))
                    )
                    sse += np.sum(distances ** 2)
        return sse
    
    def fit(self, X, stop_criterion='all'):
        start_time = time.time()
        np.random.seed(self.random_state)
        
        random_indices = np.random.choice(X.shape[0], self.k, replace=False)
        self.centroids = X[random_indices].copy()
        
        prev_sse = float('inf')
        
        for iteration in range(self.max_iter):
            distances = self._calculate_distance(X, self.centroids)
            labels = np.argmin(distances, axis=1)
            
            new_centroids = np.zeros_like(self.centroids)
            for i in range(self.k):
                cluster_points = X[labels == i]
                if len(cluster_points) > 0:
                    new_centroids[i] = cluster_points.mean(axis=0)
                else:
                    new_centroids[i] = self.centroids[i]
            
            current_sse = self._calculate_sse(X, labels, new_centroids)
            
            should_stop = False
            
            if stop_criterion == 'sse_increase' or stop_criterion == 'all':
                if iteration > 0 and current_sse > prev_sse:
                    self.converged_reason = "SSE increased"
                    self.iterations = iteration
                    should_stop = True
            
            if not should_stop and (stop_criterion == 'centroid_change' or stop_criterion == 'all'):
                if np.allclose(self.centroids, new_centroids):
                    self.converged_reason = "No change in centroids"
                    self.iterations = iteration + 1
                    self.centroids = new_centroids
                    should_stop = True
            
            if should_stop:
                break
            
            self.centroids = new_centroids
            prev_sse = current_sse
            
            if stop_criterion == 'max_iter' or stop_criterion == 'all':
                if iteration == self.max_iter - 1:
                    self.converged_reason = "Max iterations reached"
                    self.iterations = self.max_iter
                    break
        
        distances = self._calculate_distance(X, self.centroids)
        self.labels_ = np.argmin(distances, axis=1)
        
        self.time_taken = time.time() - start_time
        return self


def load_data():
    X = pd.read_csv('data.csv', header=None).values
    y = pd.read_csv('label.csv', header=None).values.flatten()
    k = len(np.unique(y))
    return X, y, k


def calculate_accuracy(true_labels, cluster_labels, k):
    cluster_to_label = {}
    
    for cluster_id in range(k):
        mask = cluster_labels == cluster_id
        if np.sum(mask) > 0:
            labels_in_cluster = true_labels[mask]
            majority_label = Counter(labels_in_cluster).most_common(1)[0][0]
            cluster_to_label[cluster_id] = majority_label
        else:
            cluster_to_label[cluster_id] = -1
    
    predicted_labels = np.array([cluster_to_label[c] for c in cluster_labels])
    accuracy = np.sum(predicted_labels == true_labels) / len(true_labels)
    
    return accuracy, cluster_to_label


def main():
    # Load data
    X, y, k = load_data()
    metrics = ['euclidean', 'cosine', 'jaccard']
    
    
    results_q1 = []
    for metric in metrics:
        kmeans = KMeans(k=k, metric=metric, max_iter=500)
        kmeans.fit(X, stop_criterion='all')
        sse = kmeans._calculate_sse(X, kmeans.labels_, kmeans.centroids)
        results_q1.append({'metric': metric, 'sse': sse})
    
    results_q1_sorted = sorted(results_q1, key=lambda x: x['sse'])
    for i, result in enumerate(results_q1_sorted, 1):
        print(f"{i}. {result['metric'].upper():12s} K-means: SSE = {result['sse']:>15.4f}")
    
    best_q1 = results_q1_sorted[0]
    print(f"\nQ1 ANSWER: {best_q1['metric'].upper()} K-means has the LOWEST SSE = {best_q1['sse']:.4f}")
    
    
    results_q2 = []
    for metric in metrics:
        kmeans = KMeans(k=k, metric=metric, max_iter=500)
        kmeans.fit(X, stop_criterion='all')
        accuracy, _ = calculate_accuracy(y, kmeans.labels_, k)
        results_q2.append({'metric': metric, 'accuracy': accuracy})
    
    results_q2_sorted = sorted(results_q2, key=lambda x: x['accuracy'], reverse=True)
    for i, result in enumerate(results_q2_sorted, 1):
        print(f"{i}. {result['metric'].upper():12s} K-means: Accuracy = {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
    
    best_q2 = results_q2_sorted[0]
    print(f"\nQ2 ANSWER: {best_q2['metric'].upper()} K-means has the HIGHEST ACCURACY = {best_q2['accuracy']:.4f} ({best_q2['accuracy']*100:.2f}%)")
    
    
    results_q3 = []
    for metric in metrics:
        kmeans = KMeans(k=k, metric=metric, max_iter=500)
        kmeans.fit(X, stop_criterion='all')
        results_q3.append({
            'metric': metric,
            'iterations': kmeans.iterations,
            'time': kmeans.time_taken
        })
    
    results_q3_iter = sorted(results_q3, key=lambda x: x['iterations'], reverse=True)
    results_q3_time = sorted(results_q3, key=lambda x: x['time'], reverse=True)
    
    print("Ranked by ITERATIONS (most to least):")
    for i, result in enumerate(results_q3_iter, 1):
        print(f"{i}. {result['metric'].upper():12s} K-means: {result['iterations']:3d} iterations, Time: {result['time']:6.2f}s")
    
    print("\nRanked by TIME (most to least):")
    for i, result in enumerate(results_q3_time, 1):
        print(f"{i}. {result['metric'].upper():12s} K-means: {result['time']:6.2f}s, Iterations: {result['iterations']:3d}")
    
    most_iter = results_q3_iter[0]
    most_time = results_q3_time[0]
    print(f"\nQ3 ANSWER:")
    print(f"  Most Iterations: {most_iter['metric'].upper()} K-means ({most_iter['iterations']} iterations)")
    print(f"  Most Time: {most_time['metric'].upper()} K-means ({most_time['time']:.2f} seconds)")
    
    
    stop_criteria = {
        'centroid_change': 'No change in centroid position',
        'sse_increase': 'SSE value increases in the next iteration',
        'max_iter': 'Maximum iterations (100) reached'
    }
    
    results_q4 = []
    for metric in metrics:
        for criterion_name, criterion_desc in stop_criteria.items():
            kmeans = KMeans(k=k, metric=metric, max_iter=100)
            kmeans.fit(X, stop_criterion=criterion_name)
            sse = kmeans._calculate_sse(X, kmeans.labels_, kmeans.centroids)
            results_q4.append({
                'metric': metric,
                'stop_criterion': criterion_name,
                'stop_criterion_desc': criterion_desc,
                'sse': sse
            })
    
    for criterion_name, criterion_desc in stop_criteria.items():
        print(f"\n{criterion_desc}:")
        criterion_results = [r for r in results_q4 if r['stop_criterion'] == criterion_name]
        criterion_results_sorted = sorted(criterion_results, key=lambda x: x['sse'])
        for i, result in enumerate(criterion_results_sorted, 1):
            print(f"{i}. {result['metric'].upper():12s} K-means: SSE = {result['sse']:>15.4f}")
    
if __name__ == "__main__":
    main()
