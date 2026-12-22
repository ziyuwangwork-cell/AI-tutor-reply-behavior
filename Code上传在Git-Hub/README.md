# What do students do after an AI tutor replies?

A behavior-log analysis of 1,324 AI tutor replies received by 302 students in introductory Python courses.
For each reply, the notebooks measure what the student did next (edit the code, run it, ask the AI again,
or nothing), how quickly, and whether the pattern changed when the tutor's prompt was made aware of the
student's recent behavior.

![First action after an AI reply, and how fast it happens](figures/fig3_first_action_and_timing.png)

## Main findings

* **Under the standard tutor, about one reply in three was followed first by another question.** Within
  60 s, 55% of replies in deployments D1–D3 were followed first by a code edit and 34% by a re-ask.
* **With the behavior-aware tutor (D4), editing came first far more often.** The share rose to 81%, and
  re-asking fell to 11%. The student-level comparison with D3, which used the same task, points the same way
  (Mann–Whitney, p < .001).
* **Task completion did not differ detectably.** It was 37% in D3 and 45% in D4 (Fisher's exact test, p = .351).
* **The harder task alone did not explain the shift.** Post-reply behavior showed no significant difference
  between the easier task (D1–D2) and the harder one (D3).

D3 and D4 were different groups of students and were not randomly assigned, so these results are
associations, not causal effects.

## Data

The analysis uses the public TutorTrace dataset:

> Barron, D., Tang, X., Dwisantika, R., Kim, M., Smith, D. H., IV, Cui, J., & Chen, Y. (2026). TutorTrace: A
> dataset and taxonomy for classifying learner behavioral states during AI-assisted programming education.
> In *Proceedings of the 39th Annual ACM Symposium on User Interface Software and Technology (UIST '26)*.
> https://doi.org/10.1145/3830398.3830712

**The dataset is not included here.** This repository holds only code, summary tables, and figures. The raw
logs and the student-level tables built from them (`data/episodes.csv`, `data/students.csv`) are left out;
notebook 02 rebuilds those two tables from the original files.

## How to run

1. Download the dataset from
   https://github.com/divadbaroon/tutortrace_dataset_and_benchmark/tree/uist and place the folder
   `TutorTrace_dataset_and_benchmark-uist` next to (or one level above) this folder. If it is elsewhere, set
   `DATA_ROOT_MANUAL` at the top of `tt_common.py` to the folder that contains `dataset/raw_telemetry`.
2. Use Python 3 with pandas, numpy, scipy, and matplotlib (all included in Anaconda).
3. Run the notebooks **in numerical order**. 01 and 02 read the raw logs and take 10–60 s each; 03–06 read
   the tables built by 02 and take a few seconds.

## Files

| File | Purpose | Main outputs |
|---|---|---|
| `tt_common.py` | Shared settings and helpers: paths, event types, loading and cleaning, figure style, statistics | — |
| `01_data_audit.ipynb` | Raw-data checks: formats, missing values, duplicate events, reply latency | `T01`–`T03` |
| `02_build_episodes.ipynb` | Builds one row per AI reply before task completion, and all indicators | `T04`–`T05`, `fig1` |
| `03_window_choice_60s.ipynb` | Why a 60-s window: cumulative curves, censoring, windows of 15–120 s | `T06`, `fig2` |
| `04_first_action.ipynb` | First action after a reply and its timing | `T07`–`T09`, `fig3` |
| `05_student_or_task.ipynb` | Student, task, or tutor: question type within student, trying before asking, task vs. intervention | `T10`–`T12`, `fig4`, `figS1` |
| `06_robustness.ipynb` | Other window lengths, off-screen episodes, replies that arrived during typing, first reply per student | `T13`–`T15`, `fig5` |

## Key processing decisions

* **Unit of analysis:** the response episode, one AI reply given before task completion. It ends at the next
  question, the first test run in which all tests pass, or the end of the session.
* **Filter flow:** 1,407 replies − 81 after task completion − 2 without a matching question = 1,324 episodes.
* **Cleaning:** about 1,150 exact duplicate events were removed, and one student's events were re-sorted by time.
* **Privacy:** the name fields in the raw logs are dropped on reading; only the dataset's numeric IDs are used.
* **Repeated records:** pooled shares use confidence intervals that resample whole students, and group
  comparisons use one value per student.

## Credits

This analysis was the part led by Ziyu Wang in a group project for MLIM7349/TDLL7349 at the University of
Hong Kong. Generative AI (Claude) was used to help write and debug the notebooks; all results were run and
checked by the group.
