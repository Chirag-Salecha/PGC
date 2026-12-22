

flowchart TD

&#x20;   A\["Start: User Configuration"] --> B\["Define Candidate Microbatch Counts"]

&#x20;   B --> C\["Set Number of Pipeline Stages"]

&#x20;   C --> D\["Set Activation Memory per Microbatch"]



&#x20;   D --> E\["Memory Analysis"]

&#x20;   E --> F\["Estimate Activation Memory per Stage"]

&#x20;   F --> G\["Calculate Peak Memory Usage"]



&#x20;   B --> H\["Microbatch Optimizer"]

&#x20;   G --> H



&#x20;   H --> I\["Check Each Candidate Against Memory Budget"]

&#x20;   I --> J{"Within Memory Budget?"}



&#x20;   J -->|No| K\["Reject Candidate"]

&#x20;   J -->|Yes| L\["Simulate Pipeline Schedule"]



&#x20;   L --> M\["Calculate Throughput"]

&#x20;   M --> N\["Compare Feasible Candidates"]



&#x20;   K --> O{"More Candidates?"}

&#x20;   N --> O



&#x20;   O -->|Yes| I

&#x20;   O -->|No| P\["Select Highest-Throughput Feasible Candidate"]

&#x20;   P --> Q\["Display Selected Microbatch Configuration"]



