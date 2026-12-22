

flowchart TD

&#x20;   A\["Create Microbatches"] --> B\["Create Forward Tasks"]

&#x20;   B --> C\["Assign Forward Tasks to Pipeline Stages"]

&#x20;   C --> D\["Execute Forward Tasks in Stage Order"]



&#x20;   D --> E\["Forward Dependencies"]

&#x20;   E --> F\["Apply Communication Delays Between Stages"]



&#x20;   F --> G\["Complete Forward Passes"]

&#x20;   G --> H\["Create Backward Tasks"]



&#x20;   H --> I\["Assign Backward Tasks to Pipeline Stages"]

&#x20;   I --> J\["Enforce Backward Dependencies"]

&#x20;   J --> K\["Apply Communication Delays"]



&#x20;   K --> L\["Execute Backward Tasks"]

&#x20;   L --> M\["Complete Pipeline Schedule"]

&#x20;   M --> N\["Validate Task Dependencies"]



