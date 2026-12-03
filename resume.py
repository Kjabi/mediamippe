from fpdf import FPDF

class ResumePDF(FPDF):
    def header(self):
        # Big Name Header
        self.set_font('Arial', 'B', 22)
        self.set_text_color(20, 40, 80) # Dark Professional Blue
        self.cell(0, 12, 'K. J. ABISHEEK', 0, 1, 'C')
        
        # Sub-header
        self.set_font('Arial', 'B', 11)
        self.set_text_color(80, 80, 80)
        self.cell(0, 6, 'Data Science & Analytics | B.Tech Artificial Intelligence', 0, 1, 'C')
        
        # Contact Line
        self.set_font('Arial', '', 10)
        self.set_text_color(50, 50, 50)
        contact = "Madurai, TN | +91-XXXXXXXXXX | abirudhu@gmail.com"
        self.cell(0, 6, contact, 0, 1, 'C')
        
        # Links Line
        self.set_font('Arial', 'I', 9)
        links = "GitHub: github.com/Kjabi | LinkedIn: linkedin.com/in/abisheekkj"
        self.cell(0, 6, links, 0, 1, 'C')
        self.ln(8) # Space after header

    def section_header(self, title):
        self.set_font('Arial', 'B', 13)
        self.set_text_color(20, 40, 80)
        self.set_fill_color(240, 243, 246) # Very light blue tint
        self.cell(0, 8, f"  {title}", 0, 1, 'L', fill=True)
        self.ln(3)

    def project_title(self, title, tech):
        self.set_font('Arial', 'B', 11)
        self.set_text_color(0, 0, 0)
        self.cell(0, 6, title, 0, 1, 'L')
        self.set_font('Arial', 'I', 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 5, f"Tech Stack: {tech}", 0, 1, 'L')

# Initialize
pdf = ResumePDF()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()

# --- PROFESSIONAL SUMMARY ---
pdf.section_header('PROFESSIONAL SUMMARY')
pdf.set_font('Arial', '', 11)
pdf.set_text_color(30, 30, 30)
summary = ("Motivated Artificial Intelligence & Data Science undergraduate with a focus on "
           "exploratory data analysis (EDA) and full-stack data handling. Experienced in "
           "building Python-based analytical pipelines, managing SQL databases, and "
           "developing UI for data collection. Skilled at translating raw datasets into "
           "visualized business insights and predictive trends.")
pdf.multi_cell(0, 6, summary)
pdf.ln(6)

# --- EDUCATION ---
pdf.section_header('EDUCATION')
pdf.set_font('Arial', 'B', 11)
pdf.cell(140, 6, 'B.Tech - Artificial Intelligence & Data Science', 0, 0)
pdf.set_font('Arial', 'B', 11)
pdf.cell(0, 6, '2025 - Present', 0, 1, 'R')
pdf.set_font('Arial', '', 11)
pdf.cell(0, 6, 'Velammal College of Engineering & Technology, Madurai', 0, 1, 'L')
pdf.ln(6)

# --- TECHNICAL SKILLS ---
pdf.section_header('TECHNICAL SKILLS')
skills = [
    ('Programming & SQL:', 'Python (Pandas, NumPy, Scikit-Learn), MySQL'),
    ('Data Analytics:', 'EDA, Data Cleaning, Statistical Summary, Trend Analysis'),
    ('Visualization:', 'Matplotlib, Seaborn, Dashboard Logic, Reporting'),
    ('Developer Tools:', 'Flask (REST APIs), Flutter, Git, VS Code, Jupyter')
]
for cat, val in skills:
    pdf.set_font('Arial', 'B', 11)
    pdf.cell(45, 7, cat, 0, 0)
    pdf.set_font('Arial', '', 11)
    pdf.cell(0, 7, val, 0, 1)
pdf.ln(6)

# --- PROJECTS ---
pdf.section_header('KEY PROJECTS')

# Project 1
pdf.project_title('Data Analysis & Trend Prediction', 'Python, Pandas, Matplotlib, NumPy')
pdf.set_font('Arial', '', 10.5)
pdf.multi_cell(0, 6, ("- Conducted end-to-end EDA on real-world datasets to identify patterns.\n"
                      "- Developed moving average models to smooth noise and highlight cycles.\n"
                      "- Applied Linear Regression to visualize and understand data trajectories."))
pdf.ln(4)

# Project 2
pdf.project_title('Hospital Management & Backend Analytics', 'Flask, MySQL, Flutter')
pdf.set_font('Arial', '', 10.5)
pdf.multi_cell(0, 6, ("- Engineered a robust data collection system for structured patient records.\n"
                      "- Optimized MySQL schemas for efficient data retrieval and reporting.\n"
                      "- Ensured high data accuracy through server-side validation using Flask."))
pdf.ln(4)

# Project 3
pdf.project_title('Face Recognition Attendance Pipeline', 'Python, OpenCV, MySQL')
pdf.set_font('Arial', '', 10.5)
pdf.multi_cell(0, 6, ("- Automated attendance workflows by linking Computer Vision to databases.\n"
                      "- Handled real-time data preprocessing and validation for student records."))
pdf.ln(4)

# Project 4
pdf.project_title('Data Collection & UI Applications', 'Flutter, Dart')
pdf.set_font('Arial', '', 10.5)
pdf.multi_cell(0, 6, ("- Designed clean, user-centric interfaces for reliable mobile data entry.\n"
                      "- Focused on form validation to reduce 'bad data' at the source of entry."))

# Save
pdf.output('Abisheek_Resume_Large.pdf')
print("Generated Larger One-Page Resume: Abisheek_Resume_Large.pdf")