export default function PersonalNote() {
  return (
    <article className="personal-note">
      <div className="hero">
        <h1>A Personal Note</h1>
      </div>

      <div className="note-body">
        <p>
          My friends and I are big MMA fans and spend a lot of Saturday nights watching the
          UFC together. Naturally, we all have strong opinions about who's going to win each
          fight, leading to plenty of debates and passionate arguments. As an active
          participant in these debates, I wanted to bring something more to the table than my
          own speculation and biases. I wanted something backed by numbers, something that
          could uncover patterns and relationships that we might overlook as fans.
        </p>

        <p>
          When my <a href="https://siebelschool.illinois.edu/academics/courses/cs361" target="_blank" rel="noopener noreferrer">statistics and probability class</a> introduced a unit on machine learning, I
          knew exactly what I wanted to do.
        </p>

        <p>
          My class introduced us to binary classification before progressing into different
          classification algorithms, model evaluation, feature engineering, and hyperparameter
          tuning. I saw this project as a fun opportunity to apply these concepts beyond the
          scope of our homework assignments. As we covered new material in class, I found
          myself thinking about how I could incorporate it into my model. I started with a
          simple logistic regression model using six features, including age, height, reach,
          and previous UFC experience. It achieved roughly 59% accuracy on its original test
          set, which I considered a promising starting point.
        </p>

        <p>
          From there, I began brainstorming what makes a fighter successful and, more
          importantly, how I could quantify it. How much does the quality of a fighter's
          previous opponents matter? How should I account for fighters with impressive
          statistics but very few professional appearances? Does a fighter's recent
          performance tell us more than their career averages? These questions eventually led
          me to engineer 48 pre-fight features, covering everything from striking efficiency
          and grappling ability to recent form and strength of opposition. I even implemented
          an Elo rating system inspired by chess to capture the quality of each fighter's
          competition. I spent a considerable amount of time experimenting with feature
          selection, statistical smoothing, dimensionality reduction, probability calibration,
          and hyperparameter tuning. I also implemented walk-forward validation to simulate
          how the model would have performed at different points in UFC history, ensuring that
          it could only learn from fights that had already occurred.
        </p>

        <p>
          Going into this project, I assumed that more sophisticated algorithms and additional
          features would naturally lead to substantially better predictions. I was surprised
          by how often that assumption fell short. After experimenting with random forests,
          XGBoost, CatBoost, generalized additive models, and ensembles, logistic regression
          still achieved the highest accuracy in my model comparisons. Expanding from six
          features to 48 also produced a much more modest improvement than I had anticipated.
          The final model achieved 63.9% accuracy across 521 held-out fights. However, when I
          isolated fights where the model assigned one fighter at least a 70% chance of
          winning, it correctly predicted 100 out of 132 outcomes, an accuracy of 75.8%. One
          of my biggest takeaways was learning to distinguish between predicting the correct
          winner and assigning a meaningful probability to that outcome. A model that predicts
          a fighter has a 51% chance of winning and one that predicts a 95% chance can receive
          the exact same accuracy score, despite making very different claims. This made me
          reconsider how I was evaluating success throughout the project.
        </p>

        <p>
          Eventually, I wanted a clean, interactive way to share what I had built with my
          friends and anyone else interested in MMA. What started as a Python experiment
          gradually evolved into a full-stack application. I designed a PostgreSQL database to
          store historical fight data, fighter statistics, and precomputed features. I also
          developed an automated ingestion pipeline that checks a <a href="https://github.com/Greco1899/scrape_ufc_stats" target="_blank" rel="noopener noreferrer"> public UFC statistics repository</a> for updates every Saturday and refreshes the
          database when new data becomes available. I built a FastAPI backend to handle
          fighter searches, retrieve statistics, and serve model predictions. On the frontend,
          I used React and TypeScript to create an interface where users can explore
          hypothetical matchups, compare fighters, understand what influenced a prediction,
          and evaluate the model's historical performance. I also implemented automated
          testing across the application. This portion of the project gave me experience
          thinking about how a machine learning model fits into a larger software system and
          what it takes to make that system useful to someone other than its developer.
        </p>

        <p>
          There are several directions I'd love to take this project in the future.
        </p>

        <p>
          First, I'm curious how the model would perform against a strategy that simply picks
          the betting favorite in every fight. Would it outperform that strategy overall? Are
          there certain confidence thresholds or types of matchups where it would have an
          advantage? I also believe that one of the biggest limitations of this project is the
          amount of available data. My dataset contains fewer than 9,000 decisive UFC fights
          spanning more than three decades, during which the sport has evolved considerably.
          Expanding the dataset to include other organizations, such as the PFL, could provide
          valuable information, particularly about fighters entering the UFC.
        </p>

        <p>
          Then there's the inherent unpredictability of the sport of MMA. A fighter can
          dominate for nearly five rounds before getting caught by a perfectly timed punch. A
          massive favorite can fall awkwardly during a takedown and suffer a fight-ending
          injury. How much of this unpredictability can we realistically account for? At what
          point are we approaching the limits of what historical statistics can tell us?
        </p>

        <p>
          Perhaps the question I find most interesting is how to account for the evolution of
          individual fighters. Fighters change weight classes, switch training camps, develop
          new skills, and adapt their strategies to specific opponents. A fighter who spent
          their last five fights striking might enter their next matchup with an entirely
          wrestling-oriented game plan. Can we predict how a fighter will approach a
          particular opponent? And if we can, can we estimate how effective that strategy will
          be?
        </p>

        <p>
          These are some of the questions that continue to make this project exciting to me.
          I'd love to hear your thoughts, suggestions, or even disagreements about the model.
        </p>

        <p>
          After all, a good argument about who's going to win a fight is what started this
          whole project.
        </p>

        <address>
          <strong>Artem Gryniv</strong>
          <a href="mailto:artem.gryniv17@gmail.com">artem.gryniv17@gmail.com</a>
          <a href="https://www.linkedin.com/in/artem-gryniv-b13542359/" target="_blank" rel="noopener noreferrer">LinkedIn</a>
          <a href="https://github.com/ArtemGryniv/UFCPredictionModel" target="_blank" rel="noopener noreferrer">GitHub repository</a>
        </address>
      </div>
    </article>
  );
}
