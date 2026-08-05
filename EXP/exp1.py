# FIND-S Algorithm Implementation

# Training data: [Sky, AirTemp, Humidity, Wind, Water, Forecast, EnjoySport]
training_data = [
    ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change', 'No'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Cool', 'Change', 'Yes']
]

# FIND-S function
def find_s(data):
    # Initialize hypothesis with first positive example
    hypothesis = None

    for example in data:
        if example[-1] == 'Yes':   # Consider only positive examples
            if hypothesis is None:
                hypothesis = example[:-1]  # First positive example
            else:
                for i in range(len(hypothesis)):
                    if hypothesis[i] != example[i]:
                        hypothesis[i] = '?'   # Generalize

    return hypothesis

# Run FIND-S
final_hypothesis = find_s(training_data)

# Display results
print('Training Examples:')
for row in training_data:
    print(row)

print('\nMost Specific Hypothesis found by FIND-S:')
print(final_hypothesis)
