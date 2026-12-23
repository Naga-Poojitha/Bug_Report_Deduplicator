Test Log — AI-42
Important: These are planned tests. Fill in the actual result and evidence after running them. Do not report PASS before execution.
#	Test input / scenario	Expected result	Actual result	Status
1	Upload the included 100-row sample CSV	CSV loads and preview is shown	Not run	NOT RUN
2	Upload an empty CSV	Clear empty-file error	Not run	NOT RUN
3	Upload a CSV missing `module`	Missing-column error	Not run	NOT RUN
4	Upload a CSV with duplicate `bug_id` values	Duplicate-ID validation error	Not run	NOT RUN
5	Two highly similar reports in the same module describing the same defect	Pair is considered as a candidate; AI decides with a reason	Not run	NOT RUN
6	Two reports with identical titles but different modules	They are never marked/grouped as duplicates	Not run	NOT RUN
7	A report has blank reproduction steps	App handles it without crashing; AI uses available details	Not run	NOT RUN
8	Groq API key is missing	Clear configuration error	Not run	NOT RUN
9	Groq returns invalid or unexpected JSON	Clear error; app does not silently accept invalid output	Not run	NOT RUN
10	Download cleaned bug list	CSV downloads and includes original reporter severity plus AI fields	Not run	NOT RUN
Manual duplicate verification (minimum 10)
Record each pair, the AI decision, your manual decision, and whether they agree.
#	Bug ID 1	Bug ID 2	AI decision	Manual decision	Match?
1					
2					
3					
4					
5					
6					
7					
8					
9					
10					
Prompt improvement experiment
Original prompt version:
One change made:
Retest cases:
Results before change:
Results after change:
Honest conclusion (helped / no clear improvement / made results worse):