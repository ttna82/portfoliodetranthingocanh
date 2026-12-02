# CareerMatch: job-offer analytics and recommendation engine
# Author: TRAN Thi Ngoc Anh (Web Analytics group project)
# Language: R (originally run in a Google Colab R notebook)
# Data: data/Data good.xlsx (scraped job offers; run from the project folder)

###############################################################################
# Project: CareerMatch – Analytics & Recommendation Engine
# Features:
# 1. Exploratory Data Analysis (Word Clouds, Locations, Frequency)
# 2. Intelligent Search (Vector Space Model / Cosine Similarity)
###############################################################################

# ==============================================================================
# 1. SETUP & LIBRARIES
# ==============================================================================
required_packages <- c("readxl", "dplyr", "tm", "wordcloud", "ggplot2",
                       "RColorBrewer", "proxy", "stringr")
new_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if(length(new_packages)) install.packages(new_packages)

library(readxl)
library(dplyr)
library(tm)
library(wordcloud)
library(RColorBrewer)
library(ggplot2)
library(proxy)
library(stringr)

# ==============================================================================
# 2. LOAD & PREPARE DATA
# ==============================================================================
raw_data <- read_excel("data/Data good.xlsx")

# Clean, Rename, and REMOVE DUPLICATES
jobs_data <- raw_data %>%
  rename(
    Job_Title        = scbrzpdj,
    Company_Name     = scizxthl,
    Location         = schzawhj,
    Sector_Tag       = scbrzpdj1,
    Industry_Tags    = scfibhhp6,
    Job_Description  = scizxthl3
  ) %>%
  filter(!is.na(Job_Title)) %>%
  # FIX 1: This removes rows where BOTH Job_Title and Company_Name are identical
  distinct(Job_Title, Company_Name, .keep_all = TRUE)

jobs_data$Full_Text <- paste(jobs_data$Job_Title, jobs_data$Sector_Tag,
                             jobs_data$Industry_Tags, jobs_data$Job_Description)

print(paste("Data Loaded:", nrow(jobs_data), "unique jobs."))

# ==============================================================================
# 3. EXPLORATORY DATA ANALYSIS
# ==============================================================================
print("--- GENERATING VISUALIZATIONS ---")

eda_corpus <- Corpus(VectorSource(jobs_data$Full_Text))
eda_corpus <- tm_map(eda_corpus, content_transformer(tolower))
eda_corpus <- tm_map(eda_corpus, removePunctuation)
eda_corpus <- tm_map(eda_corpus, removeNumbers)
eda_corpus <- tm_map(eda_corpus, removeWords, stopwords("french"))
eda_corpus <- tm_map(eda_corpus, removeWords, stopwords("english"))
custom_stops <- c("stage", "cdi", "h/f", "chez", "nous", "paris", "france",
                  "expérience", "équipe", "mission", "profil", "plus")
eda_corpus <- tm_map(eda_corpus, removeWords, custom_stops)

eda_dtm <- TermDocumentMatrix(eda_corpus)
m <- as.matrix(eda_dtm)
word_freqs <- sort(rowSums(m), decreasing=TRUE)
df_freqs <- data.frame(word = names(word_freqs), freq=word_freqs)

# Word Cloud
set.seed(1234)
layout(matrix(c(1, 2), nrow = 2), heights = c(1, 4))
par(mar=rep(0, 4))
plot.new()
text(x=0.5, y=0.5, "Market Keyword Cloud")
wordcloud(words = df_freqs$word, freq = df_freqs$freq, min.freq = 2,
          max.words = 100, random.order = FALSE, rot.per = 0.35,
          colors = brewer.pal(8, "Dark2"))

# Top 20 Terms
top_20 <- head(df_freqs, 20)
plot1 <- ggplot(top_20, aes(x = reorder(word, freq), y = freq)) +
  geom_bar(stat = "identity", fill = "#3498db") +
  coord_flip() +
  labs(title = "Top 20 Most Frequent Terms", x = "Term", y = "Frequency") +
  theme_minimal()
print(plot1)

# Top 10 Locations
loc_counts <- jobs_data %>% count(Location) %>% arrange(desc(n)) %>% head(10)
plot2 <- ggplot(loc_counts, aes(x = reorder(Location, n), y = n)) +
  geom_bar(stat = "identity", fill = "#e67e22") +
  geom_text(aes(label=n), hjust=-0.2, size=3.5) +
  coord_flip() +
  labs(title = "Top 10 Job Locations", x = "City", y = "Number of Jobs") +
  theme_minimal()
print(plot2)

# ==============================================================================
# 4. INTELLIGENT SEARCH MODEL
# ==============================================================================
print("--- RUNNING RECOMMENDATION ENGINE ---")

user_query <- "Data Engineer Scientist Senior Python SQL"
print(paste("Searching for:", user_query))

user_row <- jobs_data[1, ]
user_row$Job_Title <- "USER_QUERY"
user_row$Full_Text <- user_query
combined_data <- rbind(jobs_data, user_row)
user_index <- nrow(combined_data)

model_corpus <- Corpus(VectorSource(combined_data$Full_Text))
model_corpus <- tm_map(model_corpus, content_transformer(tolower))
model_corpus <- tm_map(model_corpus, removePunctuation)
model_corpus <- tm_map(model_corpus, removeWords, stopwords("french"))
model_corpus <- tm_map(model_corpus, removeWords, stopwords("english"))

model_dtm <- DocumentTermMatrix(model_corpus)
model_dtm <- removeSparseTerms(model_dtm, 0.995)
mat_model <- as.matrix(model_dtm)

sim_matrix <- proxy::simil(mat_model, method = "cosine")
sim_matrix <- as.matrix(sim_matrix)
match_scores <- sim_matrix[user_index, -user_index]

jobs_data$Match_Percentage <- round(match_scores * 100, 1)

# ==============================================================================
# 5. FINAL OUTPUT (FIXED CHART)
# ==============================================================================
top_matches <- jobs_data %>%
  arrange(desc(Match_Percentage)) %>%
  head(10)

# FIX 2: Create a unique label combining Title + Company
# This prevents "Data Scientist" at Company A merging with "Data Scientist" at Company B
top_matches$Label <- paste0(top_matches$Job_Title, " (", top_matches$Company_Name, ")")

# FIX 3: Truncate very long titles to 50 characters so the chart doesn't break
top_matches$Label <- stringr::str_trunc(top_matches$Label, 50)

print("------------------------------------------------")
print("TOP 10 RECOMMENDED JOBS:")
print("------------------------------------------------")
print(top_matches %>% select(Job_Title, Company_Name, Match_Percentage))

# Visualization
ggplot(top_matches, aes(x = reorder(Label, Match_Percentage), y = Match_Percentage, fill = Match_Percentage)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  scale_fill_gradient(low = "#95a5a6", high = "#2ecc71") +
  labs(title = paste("Best Matches for:", user_query),
       subtitle = "Top 10 Unique Recommendations",
       y = "Match Score (%)",
       x = "Job Title & Company") +
  theme_minimal() +
  theme(axis.text.y = element_text(size = 9)) # Adjust text size for readability

