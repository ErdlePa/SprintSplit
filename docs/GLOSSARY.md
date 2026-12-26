# Glossary

User interface, report and export use the same word for the same thing, in each language. The app formats numbers only
through `MeasurementFormatting` (decimal point or comma depending on the language, narrow space before the unit; “°”
without a space) and days only through `day_text`.

| English                 | German             | Meaning                                                     | Do not use (German)        |
|-------------------------|--------------------|-------------------------------------------------------------|----------------------------|
| Touchdown               | Touchdown          | start of the ground contact, as a keyframe                  | Aufsetzzeitpunkt           |
| Toe-off                 | Toe-off            | end of the ground contact, as a keyframe                    | Abdruckzeitpunkt           |
| touchdown, push-off     | Aufsetzen, Abdruck | the same moments as a description (“knee angle at push-off”); in the German report “Aufsatz” | |
| Event                   | Event              | a keyframe on the timeline that can be edited               |                            |
| analysed part           | Analysebereich     | part of the video that is analysed and shown                | Trim                       |
| Calibration             | Kalibrierung       | relation of points in the picture to metres on the running plane | Eichung               |
| running plane           | Laufebene          | vertical or ground plane the athlete runs in                | Messebene                  |
| Timeline                | Zeitleiste         | bar below the video with contacts and keyframes             | Timeline                   |
| Keyframe                | Keyframe           | a moment of the movement at which something is measured      | Schlüsselbild              |
| Set position            | Set-Position       | keeping still in the blocks before the start                | Fertig-Position            |
| Movement onset          | Bewegungsbeginn    | first movement out of the set position                      | Startreaktion              |
| Block exit              | Blockaustritt      | a foot leaves the block (rear or front)                     | Block-Exit                 |
| Mid-stance              | Mid-Stance         | stance foot vertically below the centre of mass             | Stützmitte                 |
| Max. knee lift          | Max. Kniehub       | highest position of the swinging knee                       |                            |
| Max. hip extension      | Max. Hüftstreckung | swing leg furthest behind the body                          |                            |
| Contact time            | Kontaktzeit        | touchdown to toe-off of the same foot                       | Bodenkontaktzeit           |
| Touchdown distance      | Aufsetzdistanz     | foot at touchdown ahead of or behind the centre of mass     |                            |
| Flight time             | Flugzeit           | toe-off to the next touchdown                               | Flugphasendauer            |
| Step length             | Schrittlänge       | distance between two consecutive touchdowns                 |                            |
| Step frequency          | Schrittfrequenz    | steps per second                                            | Kadenz                     |
| Push-off angle          | Abdruckwinkel      | line big toe–centre of mass against the ground at toe-off   |                            |
| Shin angle              | Unterschenkelwinkel | line ankle–knee against the horizontal                     |                            |
| Centre of mass, “CoM”   | Körperschwerpunkt, „KSP“ | calculated centre of mass of the athlete; the short form in tables and in the report | CoM |
| Trunk lean              | Rumpfneigung       | angle of the trunk against the vertical, in running direction | Oberkörperwinkel         |
| Block start, VMax       | Blockstart, VMax   | the two types of run                                        | Startphase, Fliegende      |
| Top speed               | Top Speed          | metric for VMax: highest speed without the variation within a step | Höchstgeschwindigkeit |
| Session                 | Session            | training session or competition day with its athletes       | Einheit, Training          |
| Recording               | Aufnahme           | an imported video of an athlete in a session                |                            |
| Athlete                 | Athlet             | the person analysed                                         | Läufer, Sportler           |
| Metric                  | Kennzahl           | a value measured                                            |                            |
| Frame                   | Bild               | a single picture of the video                               | Frame                      |
| Frame rate (fps)        | Bildrate (fps)     | frames per second; as a number always with “fps”            | Framerate                  |
| Slow-motion factor      | Zeitlupenfaktor    | how much slower the file runs than reality                  | Slow-Motion-Faktor         |
| Joint                   | Gelenkpunkt        | a point detected on the body                                | Keypoint                   |
| Joint detection         | Gelenkerkennung    | detecting the joints in the picture; “pose detection” in the documentation for developers | Pose Estimation |
| Row of cones            | Hütchenreihe       | cones 1 m apart on a lane line                              | Markierung                 |
| Lane line               | Bahnlinie          | line between two lanes                                      |                            |
| Lane width              | Bahnbreite         | centre of line to centre of line                            | Spurbreite                 |
| Cross line              | Querlinie          | line across the lanes at right angles, such as the start line |                          |
| Recording quality       | Aufnahmequalität   | rating of the recording with notes                          |                            |
| Accuracy                | Genauigkeit        | by the frame rate and how close the measured body height is to the one in the profile, in % | |
| Processor               | Rechenwerk         | what joint detection runs on (CPU or GPU)                   |                            |
| Storage folder          | Ablageort          | folder with library and analyses                            |                            |
| Recalculate             | Neu berechnen      | analyse a stored analysis again with today's code           |                            |

Angles to 1°, times to 1 ms, distances to 1 cm, speeds to 0.01 m/s.
