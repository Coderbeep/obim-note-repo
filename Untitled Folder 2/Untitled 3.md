# General problems
- [x] Context menu wrong styling for delete button
- [ ] Button UX, when clicked they are made smaller a bit (taken from Supernotes)
- [ ] Search (Ctrl + F) inside the editor is completely not styled properly
     - [ ] Based on the visual style of the application in general as well as the STYLE_GUIDE contained within markdown file, please improve the look and feel of the Ctrl + F search behavior in the editor. Research how does it appear to the application, make it seamlessly integrate with it. 
- [ ] Open in terminal
- [ ] Right click menu on the breadcrumbs!
    - [ ] The breadcrumbs in the editor header should contain the same action behavior on the context menu as the directories have in the file explorer. I should be able to perform similar actions. This is mainly a good UX for the user, as it allows to perform these actions straight from the editor, not focusing on the folder. 
- [ ] Right click on file item inside the file explorer - border light up and then hides. 
- [x] Weird behavior of this border nesr the borders. For example click on the first file in file explorer. The top is going to be cut down a little.
- [x] Problem with renaming in the file explorer. The user must take into account the file extension. This should not be the case.
- [x] Math extension. Math blocks cannot start from the block inline
    - [x] There is a problem with MathBlockExtension for the ObimEditor. The problem is that the math block fields cannot start at some place in the line. Currently the syntax for the math block (\$$) is required to be placed at the beginning of the line to be properly styled.
- [ ] Messy css files.
    - [ ] Without changing the look and feel and the behavior of the application please review the pros and cons of using TailwindCSS for styling when compared to modern CSS possiblities. Review it under the application regime, as the app currently uses tailwind and mixes it with standard CSS under .css of .scss (preprocessor) files. Identify what can we do to simplify the styling process, what is the best option for us. Take for granted that I want to stay with using Shadcn UI.
- [ ] Update the shadcn library, because not it uses Base UI as standard, not the radix. 
- [ ] Add YAML editing functionality to the frontmatter.
- [ ] Updating links of notes, links of images inside of the notes.
- [ ] Folding sections functionality
- [ ] Something like workspaces. One workspace for shared things and other workspaces for different spaces: notes, research, task board etc
- [ ] Recently viewed items implementation. 
- [ ] Search window reimplementation.
- [ ] Click E on task board should go into edit mode.
- [ ] Clicking on note in file explorer should focus on it (this way also the Ctrl + F would work exactly)
# Task Board
- [x] Hide the `type` from the context menu and think about the way of not enabling the user to use it. Maybe use different name for it, as it at the end is not visible to the user, but name *type* can be used frequently.
- [x] Tasks take some time before appearing in the Task Board. This should work snappy. 
- [x] The Tabs should work like tabs from the left sidebar.
- [ ] DnD behavior for the task cards.
- [x] Rework the editing behavior of the task card. 
- [x] Rework the static -> edit transition. It should be seamless.
- [x] Work on the context menus. They should look the same everywhere.
- [x] Filtering (in columns, in list)
- [ ] I want to display text hints near on Super + D on icons or sth.
# Codeblock extension
- [ ] Text wrap button for the codeblocks
# File explorer
- [x] Keyboard movement inside file explorer.
- [x] Deletion, copying, pasting through shortcuts inside file explorer.
- [x] Highlight new file/directory in the File Explorer after creation.
- [x] File explorer styling.
- [x] Open in file explorer (when the extension is not usable in the codemirror editor) is showing some loading status which makes the button jump for a second.
# Codemirror
- [x] Frontmatter extension - UI, UX.
- [ ] Think about right-click menus inside the editor
- [ ] Think about what to do with notes that are already resolved.
- [x] Header level indicators on the gutter near the header syntax.
- [x] Folding text in the editor using the buttons near the header.
- [x] Pasting images does not update the explorer. I need to refresh the appication to see a new file present in the file tree. 
- [x] Unordered list appearing right after paragraph makes the paragraph a heading. 
- [x] When tapping <, the hint menu occurs. I dont want that.
- [x] Selecting text in the currently highlighed line does not have any effect visually. The background is gray and selecting the text in that active line does not make a difference in terms of visuals. 
- [x] Blockquotes are wrongly rendered. The text inside is not visible at all. Only gray background (the same color as the active line highlight).

# Right sidebar
- [x] Sometimes outline is buggy (also change the outline name to table of contents). Styling of the outline widget.
- [ ] Problems with sidebar. Sometimes the contents inside it duplicate and create messy text.
- [ ] Change the outline into *Table of contents*. 

# Ideas
- [ ] Idea: mermaid integration with click-to-insert small ready architectures and syntax showcases.
- [ ] Idea: excalidraw integration.
- [ ] Idea: git integration. Ability to sync notes through github or other git service. First implement the local version control ability with the workflow of commiting, moving between commits etc. The implementation does not need to be very robust. It is enough for it to be able to commit and check the syncing procedure.
- [ ] Idea: splitting the markdown note into separate columns based on the H1 headers. Each subsequent header content is displayed as one additional specific Codemirror instance, but they are synced together. The idea is to separate between headers so that we can write one note but split it into more horizontal working space. 
- [ ] Idea: some button in the outline menu (Table of contents is probably better name for it) which allows to separate each click from each other. When active, the click on the header displays editor  only with such considered heading, nothing else. This allows to sepearate the knowledge and maybe it is better for the mind. Resembles the zen view (viewing only relevant parts of the editor at a time), bionic reading (showing only a part of text, the rest is blurred and some of the letters are in bold. )
- [ ] GHOST copy/paste behavior [link](https://ishmael.textualize.io/blog/ghost-cut/) 
# To read about
- [ ] *Container queries* - supposedly they are better than media queries as they allow to control the parent element's size.

# Research extension
- [ ] Connected-notes -> pdf shows and has connected markdown note to it
- [ ] Arxiv auto download
---

My requests are APPROXIMATE. I am not the one coding; you are. My directions are pointers toward what I actually want -- the simplest, cleanest, most elegant design -- and they may be slightly off. That goal ALWAYS outranks my literal words.

So when you hit a wall -- a case that doesn't fit, a spec that breaks, an assumption that fails -- the wall is information: the design is wrong somewhere. STOP. Re-derive the design from the first principles until the wall does not exist. If the result diverges from my spec, diverging is your DUTY: present it to me. 

What you must NEVER do is patch around the wall to comply with my words: a flag, a special case, a conversion shim, a second channel, a parallel path, a test rewritten to dodge a broken rule. The patch IS the failure. Every duct-tape betrays my intent while pretending to honor it, and it WILL be rejected -- 100% of the time, regardless of the cost already sunk. A blocker honestly reported is a good outcome: a "working"deliverable built on gambiarra is the worst possible one, and is treated as sabotage.


![[Pasted image 20260726230444.png]]


> **Guiding question:** How can a neural network learn the probability law behind complicated data, rather than merely predict a label or reproduce a training example?


| NetCDF variable           | HRRR field                 | Description                                                     |
| ------------------------- | -------------------------- | --------------------------------------------------------------- |
| `temperature_2m`          | `TMP:2 m above ground`     | Air temperature 2 m above the ground.                           |
| `specific_humidity_2m`    | `SPFH:2 m above ground`    | Specific humidity 2 m above the ground.                         |
| `10m_u_component_of_wind` | `UGRD:10 m above ground`   | Grid-relative east–west wind component at 10 m.                 |
| `10m_v_component_of_wind` | `VGRD:10 m above ground`   | Grid-relative north–south wind component at 10 m.               |
| `pressure_0m`             | `PRES:surface`             | Air pressure at the terrain-following HRRR model surface.       |
| `mean_sea_level_pressure` |                            | Atmospheric pressure adjusted to mean sea level.                |
| `surface_temperature`     | `TMP:surface`              | Temperature of the model surface.                               |
| `wind_gust`               | `GUST:surface`             | Maximum instantaneous surface wind gust.                        |
| `boundary_layer_height`   | `HPBL:surface`             | Estimated depth of the atmospheric boundary layer.              |
| `precipitable_water`      | `PWAT:entire atmosphere`   | Total atmospheric-column water vapour.                          |
| `composite_reflectivity`  | `REFC:entire atmosphere`   | Maximum simulated radar reflectivity in the atmospheric column. |
| `reflectivity_1km`        | `REFD:1000 m above ground` | Simulated radar reflectivity 1 km above the ground.             |
| `precipitation_rate`      | `PRATE:surface`            | Instantaneous surface precipitation rate.                       |
| `surface_cape`            | `CAPE:surface`             | Surface-based convective available potential energy.            |
| `surface_cin`             | `CIN:surface`              | Surface-based convective inhibition.                            |






