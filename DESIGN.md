# Design

Operate-mode interface: posters carry the colour, everything else stays quiet. Tokens and components live in `frontend/src/styles.css` and `frontend/src/ui.tsx`.

- **Theme**: light and dark through `light-dark()`, following the system unless the settings menu says otherwise. Cool neutral surfaces.
- **Colour has one meaning each**: green (`--clean`) is the main action and "ready", brick red (`--cut`) is a removed scene or a failure, ochre (`--mute`) is a muted word or a warning.
- **Type**: Hanken Grotesk for everything, fixed rem sizes, tabular numerals for times.
- **Shape**: 10-16 px radii. Lists are rows with hairlines, not cards. Shadows only on things that float (menus, dialogs, the sticky bar).
- **Controls**: 44 px targets. A choice between two to four options is a `Segmented`, with every option visible. Destructive or many-item actions ask first in a `Dialog`.
- **Motion**: 150-250 ms on state changes only, off with reduced motion.
- **Layout**: top navigation on wide screens, bottom navigation under 720 px. The one pending action of a page sits in a sticky bar.
