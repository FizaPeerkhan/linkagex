import numpy as np
import os

# Import the linkage service. 
# WARNING: This import will trigger the 46-minute loading process. 
# Let it finish! It only happens once.
from services import linkage_service

print("1. Accessing loaded data from linkage_service...")

# We need to grab the variables that linkage_service created.
# Depending on exactly how you named them in linkage_service.py, 
# you might need to change 'historical_embeddings' to 'embeddings' or 'matrix'.
# Look at the bottom of your linkage_service.py to see the exact variable name.

# Try the most common names:
embeddings_to_save = None

if hasattr(linkage_service, 'historical_embeddings'):
    embeddings_to_save = linkage_service.historical_embeddings
elif hasattr(linkage_service, 'embeddings'):
    embeddings_to_save = linkage_service.embeddings
elif hasattr(linkage_service, 'embedding_matrix'):
    embeddings_to_save = linkage_service.embedding_matrix
else:
    print("❌ Could not find the embeddings variable in linkage_service.py.")
    print("Please open linkage_service.py and check the name of the variable holding the (20000, 384) matrix.")
    exit(1)

print(f"2. Found embeddings with shape: {embeddings_to_save.shape}")
print("3. Saving to file 'historical_embeddings.npy'...")

# Save the numpy array to a file
np.save('services/historical_embeddings.npy', embeddings_to_save)

print("✅ DONE! 'historical_embeddings.npy' saved successfully.")
print("You can now stop this script and update your linkage_service.py to load this file instead.")