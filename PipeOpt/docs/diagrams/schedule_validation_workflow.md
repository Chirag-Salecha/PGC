

flowchart TD

&#x20;   A\["Generated Pipeline Schedule"] --> B\["Check Task Stage and Microbatch Ranges"]

&#x20;   B --> C\["Check Forward and Backward Task Directions"]

&#x20;   C --> D\["Check Task Durations and Start Times"]

&#x20;   D --> E\["Check Task Uniqueness and Completeness"]

&#x20;   E --> F\["Check Same-Stage Task Overlap"]

&#x20;   F --> G\["Check Forward and Backward Dependencies"]

&#x20;   G --> H\["Check Communication Delays"]



&#x20;   H --> I{"All Validation Checks Pass?"}



&#x20;   I -->|Yes| J\["Schedule Valid"]

&#x20;   I -->|No| K\["Schedule Invalid"]



&#x20;   J --> L\["Calculate Makespan"]

&#x20;   L --> M\["Calculate Utilization and Idle Time"]



&#x20;   K --> N\["Report Validation Failure"]



