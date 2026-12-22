

flowchart TD

&#x20;   A\["Start: User Configuration"] --> B\["Set Number of Stages and Microbatches"]

&#x20;   B --> C\["Set Stage Execution Times"]

&#x20;   C --> D\["Set Communication Delay"]

&#x20;   D --> E\["Choose Scheduling Strategy"]



&#x20;   E --> F\["GPipe Scheduler"]

&#x20;   E --> G\["Simplified 1F1B Scheduler"]



&#x20;   F --> H\["Generate Pipeline Tasks"]

&#x20;   G --> H



&#x20;   H --> I\["Apply Forward and Backward Dependencies"]

&#x20;   I --> J\["Generate Execution Schedule"]

&#x20;   J --> K\["Validate Schedule"]



&#x20;   K --> L{"Schedule Valid?"}

&#x20;   L -->|No| M\["Report Validation Failure"]

&#x20;   L -->|Yes| N\["Calculate Makespan"]



&#x20;   N --> O\["Calculate GPU Utilization"]

&#x20;   O --> P\["Calculate Idle Time"]

&#x20;   P --> Q\["Display Scheduling Results"]



