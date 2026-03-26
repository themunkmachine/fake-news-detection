"""############# This code is pre-processing for news_sample.csv and the #############
# The code does the following:
# 1. Imports data in data_example
# 2. Extracts tokens
# 3. Creates tags according to Pos_tag framework
# 4. Extracts all tags and creates a variable with unique tags 
# 5. Removes tags that are symbols and saves to file tags.csv
# 6. Creates two columns for each unique tag in a new dataframe: Model_data
#    - {tag}_ratio: Count of occurences of tag compared to total number of tokens (count/total)
#    - {tag}_has_zero: In case of zero occurences it provides a 1 else 0
# 7. Log normalizes the following columns as they do not seem to have full normal distribution ()
#    - PRP_ratio
#    - EX_ratio
#    - MD_ratio
#    - VBD_ratio
#    - RBR_ratio
#    - NNPS_ratio
#    - CD_ratio
#    - JJR_ratio
# 8. Adds a target for each row from example data:
#    - bias
#    - clickbait
#    - conspiracy
#    - fake
#    - hate
#    - junksci
#    - nan
#    - political
#    - reliable
#    - unknown
#    - unreliable
# 9. Saves Model_data in csv 'model_data.csv'"""

# Imports
import pandas as pd
import numpy as np
import nltk # https://www.nltk.org/
import csv
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('tagsets_json')

# 1: reading data
# read_file = "Data/news_sample.csv"
read_file = "Data/995,000_rows.csv"
data_example = pd.read_csv(read_file)

# 2: extracting tokens
data_example["keywords"] = data_example["content"].apply(nltk.word_tokenize)

# 3: Generating POS_tags
def extract_tags(keywords):
    tagged = nltk.pos_tag(keywords)
    return [tag for word, tag in tagged]

data_example["tags"] = data_example["keywords"].apply(extract_tags)

# 4: Unique tags
all_tags = set()

for tag in data_example["tags"]:
    all_tags.update(set(tag))

# 5: Remove tags that are symbols
def remove_symbols(set: set) -> list:
    symbols = ["!",'"',"'",",",":",")","(","#","$",".","``","''"]
    temp = []
    for tag in all_tags:
        if tag in symbols:
            continue
        else:
            temp = temp + [tag]
    return temp

all_tags = remove_symbols(all_tags)

with open("Data/tags.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(all_tags)

# 6: Create two new columns in new dataframe model_data
model_data = pd.DataFrame()
for tag in all_tags:
    tag_counts = data_example["tags"].apply(lambda tags_list: tags_list.count(tag))
    keyword_counts = data_example["keywords"].apply(len)

    ratio = np.where(keyword_counts > 0, tag_counts / keyword_counts, 0)

    model_data[f'{tag}_has_zero'] = (ratio > 0).astype(int)
    model_data[f'{tag}_ratio'] = ratio

# 7: Log normalizing non-normal distributed distributions
non_normal = ["PRP_ratio", "EX_ratio", "MD_ratio", "VBD_ratio", "RBR_ratio", "NNPS_ratio", "CD_ratio", "JJR_ratio"]

for dist in non_normal:
    mean = model_data[dist].mean()
    model_data[dist] = model_data[dist].replace(0,mean)

for dist in non_normal:
    model_data[f"{dist}_log"] = model_data[dist].apply(lambda x: np.log(x))

# 8: Add targets to each row based on input data
model_data["target"] = data_example["type"]

# 9: Save to csv file model_data.csv
# model_data.to_csv("Data/model_data.csv", index=False)
if i == 0:
    model_data.to_csv("Data/model_data_full.csv", index=False)
else:
    model_data.to_csv("Data/model_data_full.csv", index=False, mode = "a", header = False)


# 10: Save plots
import matplotlib.pyplot as plt
n = sum(1 for x in model_data.columns if "zero" not in x)

fig, axes = plt.subplots(n//3, 3, figsize=(12, 48))

j = 0
indexes = []
for x in model_data.columns:
    if "zero" in x:
        j +=1
    else:
        indexes += [j]
        j += 1

i = 0
for triaxis in axes:
    for axis in triaxis:
        k = indexes[i]
        model_data.hist(column = model_data.columns[k], bins = 100, ax=axis)
        i = i+1

plt.savefig("Data/distributions.pdf")