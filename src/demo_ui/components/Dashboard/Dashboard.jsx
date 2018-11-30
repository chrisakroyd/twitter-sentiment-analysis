import React from 'react';
import PropTypes from 'prop-types';
import { Route } from 'react-router';

import Demo from './Demo/Demo';

import './dashboard.scss';

class Dashboard extends React.Component {
  render() {
    return (
      <div className="dashboard">
        <div>
          <Route
            exact
            path="/"
            render={() => (
              <Demo
                status={this.props.status}
                activeText={this.props.activeText}
                process={this.props.process}
                setText={this.props.setText}
                tweets={this.props.tweets}
                loadNewTweets={this.props.tweetRefresh}
              />
            )}
          />
        </div>
      </div>
    );
  }
}

Dashboard.propTypes = {
  // Functions
  onDashClick: PropTypes.func.isRequired,
  changeDashView: PropTypes.func.isRequired,
  process: PropTypes.func.isRequired,
  setText: PropTypes.func.isRequired,
  tweetRefresh: PropTypes.func.isRequired,
  // Data
  activeView: PropTypes.string.isRequired,
  activeText: PropTypes.shape({}).isRequired,
  embeddings: PropTypes.shape({}).isRequired,
  datasets: PropTypes.shape({}).isRequired,
  models: PropTypes.shape({}).isRequired,
  results: PropTypes.shape({}).isRequired,
  tweets: PropTypes.shape({}).isRequired,
  status: PropTypes.shape({}).isRequired,
};


export default Dashboard;
