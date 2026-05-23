"""k-center greedy algorithm for core-set selection in open-set clustering."""
import torch
import numpy as np

def k_center(features, groups:int, device="cuda"):
    c = torch.zeros([groups, features.shape[1]], device=device)
    id_size = torch.zeros(groups, device=device)
    distance = torch.zeros([features.shape[0],groups], device=device)
    min_dist = torch.zeros(1, device=device)+9999
    best_id = torch.zeros(features.shape[0], device=device)
    best_c = c
    for big_epoch in range(20):
        # Randomly assign each feature to one of the clusters (k=50)
        f_id = torch.randint(groups, size=[features.shape[0]],dtype=torch.int32, device=device)
        for epoch in range(30):
            # Use the mean of the assigned features as the cluster center
            for k in range(groups):
                id_size[k] = torch.sum(f_id==k)
                if id_size[k] != 0:
                    c[k,:] = torch.mean(features[f_id==k,:],dim=0)
            # Compute distance from every feature to each cluster center and reassign to the nearest cluster
            for k in range(groups):
                distance[:,k] = torch.sum(torch.pow((features - c[k,:]),2),dim = 1)
                new_id = torch.argsort(distance,dim = 1)[:,0].type(torch.int32)
            # Exit the loop once cluster assignments stop changing
            if torch.sum(torch.abs(f_id-new_id))==0:
                break
            else:
                f_id=new_id
        total_dist = torch.zeros(1, device=device)
        for k in range(groups):
            total_dist += torch.mean(torch.sqrt(distance[f_id==k,k]))
        # Update the best assignment
        if total_dist<min_dist:
            min_dist = total_dist
            best_id = f_id
            best_c = c
    # Compute the size of each cluster based on the best assignment
    for k in range(groups):
        id_size[k] = torch.sum(best_id==k)
    # print('best_c', best_c)
    return best_id, best_c

# Function to update the cluster centers
def k_center_simple(features, f_id, c, groups:int, device="cpu"):
	id_size = torch.zeros(groups, device=device)
	distance = torch.zeros([features.shape[0],groups], device=device)

	for epoch in range(40):
		for k in range(groups):
			id_size[k] = torch.sum(f_id==k)
			if id_size[k] != 0:
                # Average across each feature dimension
				c[k,:] = torch.mean(features[f_id==k,:],dim=0)
		for k in range(groups):
			distance[:,k] = torch.sum(torch.pow((features - c[k,:]),2),dim = 1)
			new_id = torch.argsort(distance,dim = 1)[:,0].type(torch.int32)
		if torch.sum(torch.abs(f_id-new_id))==0:
			break
		else:
			f_id=new_id
			
	for k in range(groups):
		id_size[k] = torch.sum(f_id==k)

	# print('c', c)
	# print('id_size=',id_size.type(torch.int32))
	# print(np.where(id_size.cpu()!=0)[0].shape)
	
	return f_id, c, id_size