import pandas as pd
import json


# Load JSON data
data = json.loads("jobs_description.jsonl")

# Create a pandas DataFrame
df = pd.DataFrame(data)

# Convert DataFrame to CSV string
csv_output = df.to_csv(index=False) # index=False prevents writing DataFrame index as a column

# Print or save the CSV output
print(csv_output)

# To save to a file:
df.to_csv('output.csv', index=False)